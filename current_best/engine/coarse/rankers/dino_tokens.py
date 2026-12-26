import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from coarse.common import PRIOR_M, level_of, mpp_of, nms_cells
from coarse.photo import canvas_of, load_frame

SHARED_BLOCKS = 7
BUILD_BATCH = 8
INT8_SCALE = 127.0
STAT_SAMPLE = 200000
TILE = 256
FFT_CHUNK = 8
CELL_VALID, MIN_CELLS = 0.7, 20
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

DEFAULTS = dict(
    hub="dinov2_vitb14", facet="v9", dims=128,
    top_robust=200, robust_q=0.5,
    hyp_yaw=[-30, -20, -10, 0, 10, 20, 30], hyp_scale=[0.87, 0.93, 1.0, 1.07, 1.15],
    ref_yaw=[-5, 0, 5], ref_scale=[0.95, 1.0, 1.05],
    search="always",
    n_out=20,
    batch=8,
    corr_batch=8,
    drop_blank=None,
)


class Reads(torch.utils.data.Dataset):
    def __init__(self, scene, xy, px, mpp):
        self.scene, self.xy, self.px, self.mpp = scene, xy, px, mpp

    def __len__(self):
        return len(self.xy)

    def __getitem__(self, i):
        a, v = self.scene.window(self.xy[i][0], self.xy[i][1], self.px, self.mpp)
        return torch.from_numpy(a), torch.from_numpy(v.astype(np.float32))[None]


LORA_ALPHA = 2.0


def merge_lora(net, lora, alpha=LORA_ALPHA):
    net = copy.deepcopy(net)
    downs = {k[: -len(".down.weight")]: v for k, v in lora.items() if k.endswith(".down.weight")}
    for name, down in downs.items():
        up = lora[name + ".up.weight"]
        layer = net.get_submodule(name)
        with torch.no_grad():
            layer.weight += alpha * (up.float() @ down.float()).to(layer.weight.dtype).to(layer.weight.device)
    return net.eval().requires_grad_(False)


class _Done(Exception):
    pass


def half_weights(net):
    for m in net.modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):
            m.half()
    return net


def _attention(at, x, mask):
    B, N, C = x.shape
    q, k, v = (t.transpose(1, 2) for t in torch.unbind(at.qkv(x).reshape(B, N, 3, at.num_heads, C // at.num_heads), 2))
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return at.proj(x.transpose(1, 2).reshape(B, N, C))


class Dino:
    win, cell, keep = 322, 14, 12

    def __init__(self, hub, facets, dev, photo_lora=None):
        self.dev, self.facets = dev, facets
        hub_dir = Path(torch.hub.get_dir())
        local = hub_dir / "facebookresearch_dinov2_main"
        for required in (local / "hubconf.py", hub_dir / "checkpoints" / f"{hub}_pretrain.pth"):
            if not required.is_file():
                raise FileNotFoundError(f"Offline DINOv2 asset missing: {required}")
        net = torch.hub.load(str(local), hub, source="local")
        self.net = net.to(dev).eval().requires_grad_(False)
        self.n = self.win // self.cell
        self.tnet = self.net
        if photo_lora:
            ck = torch.load(photo_lora, map_location="cpu", weights_only=True)
            assert ck.get("photo_only") and ck.get("lora"), f"{photo_lora}: not a photo-side LoRA checkpoint"
            assert abs(float(ck.get("alpha", LORA_ALPHA)) - LORA_ALPHA) < 1e-9, "photo LoRA trained with another alpha"
            self.tnet = merge_lora(self.net, ck["lora"], alpha=LORA_ALPHA)
        if str(dev).startswith("cuda"):
            half_weights(self.net)
            if self.tnet is not self.net:
                half_weights(self.tnet)

    @staticmethod
    def prep(x):
        x = x.float() / 255
        x = x.expand(-1, 3, -1, -1) if x.shape[1] == 1 else x
        m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
        return (x - m) / s

    def trunk(self, x):
        t = self.net.prepare_tokens_with_masks(x)
        for blk in self.net.blocks[:SHARED_BLOCKS]:
            t = blk(t)
        return t

    @torch.no_grad()
    def __call__(self, x, valid=None, ring=0):
        x = self.prep(x)
        if valid is not None:
            return self.sparse(x, valid, ring)
        vit, cap, hs = self.tnet, {}, []
        need = sorted({int(f[1:]) - 1 for f in self.facets})
        stop = need[-1] if all(f[0] != "t" for f in self.facets if int(f[1:]) - 1 == need[-1]) else None

        def grab(mod, i, o, b):
            cap[b] = o
            if b == stop:
                raise _Done
        for b in need:
            hs.append(vit.blocks[b].attn.qkv.register_forward_hook(lambda mod, i, o, b=b: grab(mod, i, o, b)))
        out = {}
        try:
            with torch.autocast("cuda", enabled=x.device.type == "cuda"):
                t, tb = vit.prepare_tokens_with_masks(x), {}
                for i, blk in enumerate(vit.blocks[:need[-1] + 1]):
                    t = blk(t)
                    if i in need:
                        tb[i] = t
        except _Done:
            pass
        finally:
            for h in hs:
                h.remove()
        skip, d = 1 + getattr(vit, "num_register_tokens", 0), t.shape[-1]
        h, w = x.shape[2] // self.cell, x.shape[3] // self.cell
        for f in self.facets:
            b = int(f[1:]) - 1
            v = tb[b][:, skip:] if f[0] == "t" else cap[b][:, skip:, {"q": (0, d), "k": (d, 2 * d), "v": (2 * d, 3 * d)}[f[0]][0]:{"q": d, "k": 2 * d, "v": 3 * d}[f[0]]]
            out[f] = v.float().transpose(1, 2).reshape(len(x), -1, h, w)
        return out

    @torch.no_grad()
    def sparse(self, x, valid, ring=0):
        vit = self.tnet
        blocks = {int(f[1:]) for f in self.facets}
        if len(blocks) != 1 or any(f[0] not in "qkv" for f in self.facets):
            raise ValueError(f"sparse() serves q / k / v facets of one block, not {self.facets}")
        last = blocks.pop() - 1
        h, w = x.shape[2] // self.cell, x.shape[3] // self.cell
        cov = F.max_pool2d(valid.float(), self.cell)
        if ring > 0:
            cov = F.max_pool2d(cov, 2 * ring + 1, 1, ring)
        keep = [k.nonzero()[:, 0] for k in cov.flatten(1) > 0]
        with torch.autocast("cuda", enabled=x.device.type == "cuda"):
            t = vit.prepare_tokens_with_masks(x)
            B, n_all, C = t.shape
            s = n_all - h * w
            L = s + max(len(k) for k in keep)
            u = t.new_zeros(B, L, C)
            real = torch.zeros(B, L, dtype=torch.bool, device=x.device)
            for b, k in enumerate(keep):
                u[b, :s], u[b, s:s + len(k)] = t[b, :s], t[b, s + k]
                real[b, :s + len(k)] = True
            del t
            mask = None if bool(real.all()) else real[:, None, None, :]
            for blk in vit.blocks[:last]:
                u = u + blk.ls1(_attention(blk.attn, blk.norm1(u), mask))
                u = u + blk.ls2(blk.mlp(blk.norm2(u)))
            blk = vit.blocks[last]
            qkv = blk.attn.qkv(blk.norm1(u))
        out = {}
        for f in self.facets:
            j = "qkv".index(f[0])
            full = torch.zeros(B, h * w, C, device=x.device)
            for b, k in enumerate(keep):
                full[b, k] = qkv[b, s:s + len(k), j * C:(j + 1) * C].float()
            out[f] = full.transpose(1, 2).reshape(B, C, h, w)
        return out


def fit_pca(sample, dims):
    mu = sample.mean(0)
    if sample.shape[1] <= dims:
        return mu, None, None
    _, _, V = torch.pca_lowrank(sample - mu, q=dims, center=False, niter=4)
    return mu, V, None


def project(t, pca):
    mu, V, _ = pca
    x = t.permute(0, 2, 3, 1) - mu
    if V is not None:
        x = x @ V
    return F.normalize(x, dim=-1).permute(0, 3, 1, 2)


PCA_FIT_READS = 512     # map reads, spread evenly over the whole level, that the map-wide PCA is fitted on (pca_fit map_wide)
PCA_MIN_TOKENS = 2000   # fewer real-ground tokens than this in those reads: fit on all their tokens instead (and say so)
PCA_SEED = 0


def pca_reads(scene, ext, mpp, n_reads=PCA_FIT_READS):
    """Top-left corners of n_reads reads spread evenly (row-major stride) over the level's whole read grid, the grid read_rows walks."""
    b, s, n, keep = scene.b, ext.cell * mpp, ext.n, ext.keep
    start = (n - keep) // 2
    H, W = grid_size(scene, ext, mpp)
    rows, cols = int(math.ceil(H / keep)) + 1, int(math.ceil(W / keep)) + 1
    idx = sorted(set(np.linspace(0, rows * cols - 1, min(n_reads, rows * cols)).round().astype(int).tolist()))
    return [(b.left + ((k % cols) * keep - start) * s, b.top - ((k // cols) * keep - start) * s) for k in idx]


def fit_map_pca(scene, ext, mpp, dims, facet, workers=0, n_reads=PCA_FIT_READS, seed=PCA_SEED, log=print):
    """audit 5 Dec (P4.5): the stock PCA fitted on tokens of real ground from the whole map, not on the first batch of reads (the map's
    top-left edge, all blank fill on d1 and dev2). Reads spread evenly over the level; only the kept centre tokens of each read whose cell is
    at least CELL_VALID real pixels; at most STAT_SAMPLE of them (even stride); a fixed seed for pca_lowrank. -> (pca, info dict)."""
    n, keep = ext.n, ext.keep
    start = (n - keep) // 2
    xy = pca_reads(scene, ext, mpp, n_reads)
    dl = torch.utils.data.DataLoader(Reads(scene, xy, ext.win, mpp), batch_size=32, num_workers=workers, prefetch_factor=4 if workers else None)
    toks, alls, nval, ntot = [], [], 0, 0
    with torch.no_grad():
        for a, v in dl:
            t = torch.cat([ext(a[i:i + BUILD_BATCH].to(ext.dev))[facet] for i in range(0, len(a), BUILD_BATCH)])[:, :, start:start + keep, start:start + keep]
            val = F.avg_pool2d(v, ext.cell)[:, :, start:start + keep, start:start + keep].to(t.device)
            t = t.permute(0, 2, 3, 1).flatten(0, 2).float().cpu()
            ok = (val.permute(0, 2, 3, 1).flatten() >= CELL_VALID).cpu()
            toks.append(t[ok])
            alls.append(t[:: 9])
            nval, ntot = nval + int(ok.sum()), ntot + len(ok)
    sample = torch.cat(toks)
    fallback = len(sample) < PCA_MIN_TOKENS
    if fallback:
        log(f"map-wide PCA: only {len(sample)} real-ground tokens in {len(xy)} reads; fitting on all their tokens")
        sample = torch.cat(alls)
    sample = sample[:: max(1, len(sample) // STAT_SAMPLE)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        pca = canonical_signs(fit_pca(sample, dims))
    info = dict(mode="map_wide", mpp=mpp, reads=len(xy), tokens_fit=len(sample), real_ground_share=nval / max(1, ntot),
                fallback_all_tokens=fallback, seed=seed)
    log(f"map-wide PCA at {mpp:.3f} m/px: {len(xy)} reads, {nval}/{ntot} tokens on real ground, fitted on {len(sample)}")
    return pca, info


def canonical_signs(pca):
    """audit 5 Dec (#26): a PCA component's sign is arbitrary, and pca_lowrank picked different signs for 7 of 128 components on two PARAM nodes
    from the same tokens (so every token file differed). Flip each component so its largest-magnitude entry is positive: the same tokens then give
    the same store on any machine. Answers do not change either way (photo and map share the PCA; cosine scores ignore a common sign)."""
    mu, V, rest = pca
    if V is None:
        return pca
    s = torch.sign(V.gather(0, V.abs().argmax(0, keepdim=True)))
    s[s == 0] = 1
    return mu, V * s, rest


def first_batch_share(scene, ext, mpp):
    """Share of real map in the reads the first_batch PCA is fitted on (the first 32 reads of the level), for the record."""
    b, s, n, keep = scene.b, ext.cell * mpp, ext.n, ext.keep
    start = (n - keep) // 2
    cols = int(math.ceil(grid_size(scene, ext, mpp)[1] / keep)) + 1
    xy = [(b.left + (j * keep - start) * s, b.top - (0 - start) * s) for j in range(min(32, cols))]
    return float(np.mean([scene.window(x, y, ext.win, mpp)[1].mean() for x, y in xy]))


def save_pca(path, pca):
    torch.save(tuple(None if p is None else p.cpu() for p in pca), path)


def same_pca(a, b):
    """Two pca.pt tuples hold the same tensors (torch.save writes the file name into the archive, so files cannot be compared by bytes)."""
    return len(a) == len(b) and all((x is None and y is None) or (x is not None and y is not None and torch.equal(x.cpu(), y.cpu())) for x, y in zip(a, b))


def grid_size(scene, ext, mpp):
    b, s = scene.b, ext.cell * mpp
    return int(math.ceil((b.top - b.bottom) / s)), int(math.ceil((b.right - b.left) / s))


def read_rows(scene, ext, mpp, dims, pcas, workers, facet, only=None):
    b, s, n, keep = scene.b, ext.cell * mpp, ext.n, ext.keep
    start = (n - keep) // 2
    H, W = grid_size(scene, ext, mpp)
    rows, cols = int(math.ceil(H / keep)) + 1, int(math.ceil(W / keep)) + 1
    ij = [(i, j) for i in (range(rows) if only is None else only) for j in range(cols)]
    xy = [(b.left + (j * keep - start) * s, b.top - (i * keep - start) * s) for i, j in ij]
    dl = torch.utils.data.DataLoader(Reads(scene, xy, ext.win, mpp), batch_size=32, num_workers=workers, prefetch_factor=4 if workers else None)
    k = 0
    for a, v in dl:
        t = torch.cat([ext(a[i:i + BUILD_BATCH].to(ext.dev))[facet] for i in range(0, len(a), BUILD_BATCH)])
        val = F.avg_pool2d(v, ext.cell)[:, :, start:start + keep, start:start + keep]
        if facet not in pcas:
            pcas[facet] = fit_pca(t.permute(0, 2, 3, 1).flatten(0, 2)[:: 3].float(), dims)
        t = project(t, pcas[facet])[:, :, start:start + keep, start:start + keep].cpu()
        for tt, u in zip(t, val):
            i, j = ij[k]
            k += 1
            r, c = i * keep, j * keep
            hh, ww = min(keep, H - r), min(keep, W - c)
            if hh <= 0:
                continue
            if j == 0:
                T, U = torch.zeros(t.shape[1], hh, W, dtype=torch.float16), torch.zeros(1, hh, W)
            if ww > 0:
                T[:, :, c:c + ww], U[:, :, c:c + ww] = tt[:, :hh, :ww].half(), u[:, :hh, :ww]
            if j == cols - 1:
                yield r, T, U


class Store:

    CHUNK = 144

    def __init__(self, M, V, x0, y0, s, mean, std):
        self.M, self.V, self.x0, self.y0, self.s, self.mean, self.std = M, V, x0, y0, s, mean, std

    def dense(self, dev):
        M = self.M.to(dev)
        if M.dtype == torch.int8:
            M = (M.float() / INT8_SCALE).half()
        return M.float()

    @classmethod
    def n_bands(cls, scene, ext, level):
        return math.ceil(grid_size(scene, ext, mpp_of(level))[0] / cls.CHUNK)

    @classmethod
    def write(cls, d, scene, ext, level, pcas, workers, log, facet, bands=None):
        t0, mpp, k = time.time(), mpp_of(level), cls.CHUNK
        assert k % ext.keep == 0
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        H, W = grid_size(scene, ext, mpp)
        if bands is not None:
            assert facet in pcas, ("a split build needs a fixed PCA (a PCA fitted on the first batch would differ between shards): build the stock "
                                   "store with pca_fit map_wide, whose prep stage fits and saves it first")
        todo = [b for b in (range(cls.n_bands(scene, ext, level)) if bands is None else bands) if not (d / f"band_{b}.done").exists()]
        per = k // ext.keep
        only = [i for b in todo for i in range(b * per, min((b + 1) * per, math.ceil(H / ext.keep)))]
        band = vb = None
        for r, T, U in read_rows(scene, ext, mpp, DEFAULTS["dims"], pcas, workers, facet, only):
            hh = T.shape[1]
            if band is None:
                band, vb = torch.zeros(T.shape[0], k, W, dtype=torch.float16), np.zeros((k, W), np.uint8)
            band[:, r % k:r % k + hh] = T
            vb[r % k:r % k + hh] = (U[0] >= CELL_VALID).numpy()
            if (r + hh) % k == 0 or r + hh == H:
                top, n = r // k * k, r % k + hh
                for c in range(0, W, k):
                    np.save(d / f"m_{top // k}_{c // k}.npy", (band[:, :n, c:c + k].float() * INT8_SCALE).round().to(torch.int8).numpy())
                    np.save(d / f"v_{top // k}_{c // k}.npy", vb[:n, c:c + k])
                if not (d / "pca.pt").exists():     # audit 5 Dec: saved with the first band, so a resumed level reloads it (was: only at finish,
                    save_pca(d / "pca.pt", pcas[facet])     # so a resume refitted the PCA on the remaining rows and mixed two PCA spaces)
                (d / f"band_{top // k}.done").write_text("")
        del band
        log(f"grid {mpp:.3f} m/px: {len(todo)} band(s) of {cls.n_bands(scene, ext, level)} built, {time.time() - t0:.0f} s")
        return cls.finish(d, scene, ext, level, pcas, log, facet) if bands is None else None

    @classmethod
    def finish(cls, d, scene, ext, level, pcas, log, facet):
        d, k, mpp = Path(d), cls.CHUNK, mpp_of(level)
        H, W = grid_size(scene, ext, mpp)
        nb = cls.n_bands(scene, ext, level)
        miss = [b for b in range(nb) if not (d / f"band_{b}.done").exists()]
        assert not miss, f"{d}: bands {miss[:10]} of {nb} not built"
        V = np.zeros((H, W), np.uint8)
        for b in range(nb):
            for c in range(0, W, k):
                v = np.load(d / f"v_{b}_{c // k}.npy")
                V[b * k:b * k + v.shape[0], c:c + v.shape[1]] = v
        C = np.load(d / "m_0_0.npy", mmap_mode="r").shape[0]
        mean, std = cls._stats(d, V, C)
        assert facet in pcas, f"{d}: no PCA to finish this level with (no saved pca.pt anywhere in the store)"
        save_pca(d / "pca.pt", pcas[facet])
        s = ext.cell * mpp
        json.dump(dict(C=C, H=H, W=W, chunk=k, x0=scene.b.left, y0=scene.b.top, s=s, mean=mean.tolist(), std=std.tolist()), open(d / "meta.json", "w"))
        log(f"grid {mpp:.3f} m/px: {H} x {W} cells finished")
        return H, W, C, s

    @classmethod
    def _stats(cls, d, V, C):
        k = cls.CHUNK
        step, seen, out = max(1, int(V.sum(dtype=np.int64)) // STAT_SAMPLE), 0, []
        for top in range(0, V.shape[0], k):
            rr, cc = V[top:top + k].nonzero()
            pick = (seen + np.arange(len(rr))) % step == 0
            seen += len(rr)
            rr, cc = rr[pick], cc[pick]
            part = np.empty((len(rr), C), np.float16)
            for j in np.unique(cc // k):
                w = cc // k == j
                part[w] = np.load(d / f"m_{top // k}_{j}.npy", mmap_mode="r")[:, rr[w], cc[w] - j * k].T
            out.append(part)
        sub = torch.from_numpy(np.concatenate(out)).float() / INT8_SCALE
        return sub.mean(0), sub.std(0).clamp(min=1e-4)

    @staticmethod
    def load_pca(d, dev):
        return torch.load(Path(d) / "pca.pt", map_location=dev)


def correlate(P, m, fft, fft_valid):
    return correlate_many([P], [m], fft, fft_valid)[0]


def correlate_many(Ps, ms, fft, fft_valid):
    out = []
    for S, den, m in zip(fft.many([P * m for P, m in zip(Ps, ms)]), fft_valid.many(ms), ms):
        den = den.round()
        S = S / den.clamp(min=1)
        S[den < max(MIN_CELLS, 0.5 * m.sum().item())] = float("nan")
        out.append(S)
    return out


class MapFFT:

    def __init__(self, M, group=8):
        self.M, self.group, self.pad, self.f = M, max(1, int(group)), -1, None

    def _tiles(self, i, c=FFT_CHUNK):
        x = F.pad(self.M[i:i + c], (self.pad, self.pad_w, self.pad, self.pad_h))
        f = torch.fft.rfft2(x.unfold(1, self.T, self.B).unfold(2, self.T, self.B).flatten(1, 2))
        return f.permute(2, 3, 0, 1).reshape(-1, f.shape[0], f.shape[1])

    def _prepare(self, pad):
        H, W = self.M.shape[1:]
        self.f = None
        self.pad = int(pad * 1.25) + 1
        self.T = TILE
        while self.T < 2 * self.pad:
            self.T *= 2
        self.B = self.T - self.pad
        self.ny, self.nx = -(-(H + self.pad) // self.B), -(-(W + self.pad) // self.B)
        self.pad_h, self.pad_w = (self.ny - 1) * self.B + self.T - self.pad - H, (self.nx - 1) * self.B + self.T - self.pad - W
        self.f = torch.empty(self.T * (self.T // 2 + 1), len(self.M), self.ny * self.nx, dtype=torch.complex64, device=self.M.device)
        for i in range(0, len(self.M), FFT_CHUNK):
            self.f[:, i:i + FFT_CHUNK] = self._tiles(i)

    def many(self, Ks):
        H, W = self.M.shape[1:]
        pads = [K.shape[-1] - 1 for K in Ks]
        if max(pads) > self.pad:
            self._prepare(max(pads))
        T, P, C, out = self.T, self.T * (self.T // 2 + 1), len(self.M), []
        for g in range(0, len(Ks), self.group):
            grp, acc = Ks[g:g + self.group], 0
            k = torch.empty(P, len(grp), C, dtype=torch.complex64, device=self.M.device)
            for j, K in enumerate(grp):
                for a in range(0, C, FFT_CHUNK):
                    b = min(a + FFT_CHUNK, C)
                    k[:, j, a:b] = torch.fft.rfft2(K[a:b].flip((1, 2)), s=(T, T)).permute(1, 2, 0).reshape(P, b - a)
            acc = acc + torch.bmm(k, self.f)
            del k
            y = torch.fft.irfft2(acc.reshape(T, T // 2 + 1, len(grp), -1).permute(2, 3, 0, 1), s=(T, T))[:, :, self.pad:, self.pad:]
            y = y.reshape(len(grp), self.ny, self.nx, self.B, self.B).permute(0, 1, 3, 2, 4).reshape(len(grp), self.ny * self.B, self.nx * self.B)
            out += [y[j, :H + p, :W + p] for j, p in enumerate(pads[g:g + self.group])]
        return out


RUNMAX_MIN = 17


def runmax(x, r, dim=-1):
    w, d = 2 * r + 1, dim % x.dim()
    n = x.shape[d]
    m = F.pad(x, [0, 0] * (x.dim() - 1 - d) + [r, r], value=float("-inf"))
    k = 1
    while 2 * k <= w:
        L = m.shape[d]
        m = torch.maximum(m.narrow(d, 0, L - k), m.narrow(d, k, L - k))
        k *= 2
    return torch.maximum(m.narrow(d, 0, n), m.narrow(d, w - k, n))


def peaks(S, allow, nms, k):
    Z = S.nan_to_num(-1e9).where(allow, torch.tensor(-1e9, device=S.device))
    w = 2 * nms + 1
    if w >= RUNMAX_MIN:
        mp = runmax(runmax(Z, nms, -1), nms, -2)
    else:
        mp = F.max_pool2d(F.max_pool2d(Z[None, None], (1, w), 1, (0, nms)), (w, 1), 1, (nms, 0))[0, 0]
    v, ix = (Z.where(Z == mp, torch.tensor(-1e9, device=S.device))).flatten().topk(min(k, Z.numel()))
    ok = v > -1e8
    return ix[ok] % S.shape[1], ix[ok] // S.shape[1], v[ok]


def peak_coordinates(xx, yy, ix, iy):
    return [tuple(point) for point in torch.stack((xx[iy, ix], yy[iy, ix]), dim=1).tolist()]


def windows_at(M, ys, xs, n, pad):
    H, W = M.shape[1:]
    out = torch.zeros(len(ys), M.shape[0], n, n, device=M.device)
    for i, (yy, xx) in enumerate(zip(ys.tolist(), xs.tolist())):
        r, c = yy - pad, xx - pad
        r0, c0, r1, c1 = max(r, 0), max(c, 0), min(r + n, H), min(c + n, W)
        if r1 > r0 and c1 > c0:
            out[i, :, r0 - r:r1 - r, c0 - c:c1 - c] = M[:, r0:r1, c0:c1]
    return out


def rerank_robust(P, m, wins, q=0.5):
    c = (wins * P[None]).sum(1)[:, m[0] > 0]
    return c.topk(max(1, int(q * c.shape[1])), dim=1)[0].mean(1)


def _centre(T, mu):
    return F.normalize(T.permute(1, 2, 0) - mu, dim=-1).permute(2, 0, 1)


class Locator:
    def __init__(self, ext, pcas, facet, dev, cfg=None):
        self.ext, self.pcas, self.facet, self.dev = ext, pcas, facet, dev
        self.cfg = {**DEFAULTS, **(cfg or {})}

    def _embed(self, jobs):
        out, sizes = [None] * len(jobs), {}
        for i, j in enumerate(jobs):
            sizes.setdefault(j[0].shape, []).append(i)
        for idx in sizes.values():
            for k in range(0, len(idx), self.cfg["batch"]):
                part = idx[k:k + self.cfg["batch"]]
                x = torch.from_numpy(np.stack([jobs[i][0] for i in part]))[:, None].to(self.dev)
                inv = torch.tensor([jobs[i][2] for i in part], device=self.dev)
                m = torch.from_numpy(np.stack([jobs[i][1] for i in part]).astype(np.float32))[:, None].to(self.dev)
                if self.cfg.get("invert_photo_only"):     # audit 5 Dec: only the photo's pixels flip; the blank border stays 0, as adapter W saw it
                    x = torch.where(inv[:, None, None, None] & (m > 0), 255 - x, x)
                else:                                     # old: the whole canvas flips, so the blank border becomes 255
                    x[inv] = 255 - x[inv]
                feats = self.ext(x, valid=m, ring=int(self.cfg["drop_blank"]))
                P = project(feats[self.facet], self.pcas[self.facet])
                mk = (F.avg_pool2d(m, self.ext.cell) >= CELL_VALID).float()
                for b, i in enumerate(part):
                    out[i] = P[b], mk[b]
        return out

    def _geometry(self, st, n, px, py):
        pad, s = n - 1, st.s
        jj = st.x0 + (torch.arange(st.M.shape[2] + pad, device=self.dev).float() - pad + n / 2) * s
        ii = st.y0 - (torch.arange(st.M.shape[1] + pad, device=self.dev).float() - pad + n / 2) * s
        yy, xx = torch.meshgrid(ii, jj, indexing="ij")
        return xx, yy, torch.hypot(xx - px, yy - py) <= PRIOR_M

    def _robust(self, Pc, mk, S, Mc, allow, n, nms):
        ix, iy, _ = peaks(S, allow, nms, self.cfg["top_robust"])
        if not len(ix):
            return None
        rs = torch.cat([rerank_robust(Pc, mk, windows_at(Mc, iy[i:i + 25], ix[i:i + 25], n, n - 1), self.cfg["robust_q"]) for i in range(0, len(ix), 25)])
        order = rs.argsort(descending=True)
        z = float((rs[order[0]] - rs.mean()) / rs.std().clamp(min=1e-9)) if len(rs) > 1 else 0.0
        return ix[order], iy[order], z

    def locate(self, f, scene, st, px, py, level=None):
        t0 = time.time()
        mpp = mpp_of(level_of(f["gsd"]) if level is None else level)     # audit 5 Dec: level passed in (was: PL.level_of swapped process-wide)
        dev = self.dev
        V, mu = st.V.to(dev), st.mean.to(dev)
        Mc = st.dense(dev)
        Mc -= mu[:, None, None]
        Mc /= Mc.norm(dim=0, keepdim=True).clamp(min=1e-12)
        fft, fft_valid = (MapFFT(a, self.cfg["corr_batch"]) for a in (Mc, V))
        nms = nms_cells(st.s)
        out = dict(t_load=0.0)
        img = load_frame(f["path"], f["cam"])
        north = scene.north_az(float(f["lat"]), float(f["lon"]))
        geo, nv = {}, [0]

        def embed(jobs):
            nv[0] += len(jobs)
            return self._embed(jobs)

        def canvas(dy=0.0, ds=1.0):
            return canvas_of(f, img, north, mpp, self.ext.cell, dy, ds)

        def geometry(n):
            if n not in geo:
                geo[n] = self._geometry(st, n, px, py)
            return geo[n]

        def score(P, mk):
            Pc = _centre(P, mu)
            return Pc, mk, correlate(Pc, mk, fft, fft_valid)

        def scores(jobs):
            for g in range(0, len(jobs), fft.group):
                Pcs = [_centre(P, mu) for P, _ in jobs[g:g + fft.group]]
                mks = [mk for _, mk in jobs[g:g + fft.group]]
                yield from zip(Pcs, mks, correlate_many(Pcs, mks, fft, fft_valid))

        def answer(Pc, mk, S):
            n = Pc.shape[-1]
            xx, yy, allow = geometry(n)
            r = self._robust(Pc, mk, S, Mc, allow, n, nms)
            if r is None:
                return [], -1e9
            ix, iy, z = r
            k = self.cfg["n_out"]
            return peak_coordinates(xx, yy, ix[:k], iy[:k]), z

        P, mk = embed([(*canvas(), False)])[0]
        t1 = time.time()
        reported = score(P, mk)
        out["reported"], out["z_reported"] = answer(*reported)
        out["t_tokens"], out["t_reported"] = t1 - t0, time.time() - t1
        if self.cfg["search"] == "off":
            out["n_versions"] = nv[0]
            return out

        t2 = time.time()
        pols = (False, True)
        done = {(0.0, 1.0, False): reported}
        state = dict(pool=[], best=None)

        def zmap(Pc, Sh):
            _, _, allow = geometry(Pc.shape[-1])
            fin = Sh[allow & ~Sh.isnan()]
            if len(fin) < 2:
                return None
            return float((Sh.nan_to_num(-1e9).where(allow, torch.tensor(-1e9, device=dev)).max() - fin.mean()) / fin.std().clamp(min=1e-9))

        def hyp(pairs):
            keys = [(dy, ds, inv) for dy, ds in pairs for inv in pols]
            canvases = {p: canvas(*p) for p in pairs}
            new = [k for k in keys if k not in done]
            scored = scores(embed([(*canvases[k[:2]], k[2]) for k in new]))
            for k in keys:
                Pc, mkh, Sh = done[k] if k in done else next(scored)
                z = zmap(Pc, Sh)
                if z is None:
                    continue
                state["pool"].append((z, *k))
                if state["best"] is None or z > state["best"][0][0]:
                    state["best"] = state["pool"][-1], (Pc, mkh, Sh)

        hyp([(float(dy), float(ds)) for dy in self.cfg["hyp_yaw"] for ds in self.cfg["hyp_scale"]])
        pool, best = state["pool"], state["best"]
        if pool:
            b = best[0]
            hyp([(b[1] + ddy, b[2] * dds) for ddy in self.cfg["ref_yaw"] for dds in self.cfg["ref_scale"] if ddy or dds != 1.0])
        if not pool:
            out["searched"], out["z_searched"], out["hyp"] = [], -1e9, None
        else:
            (z_, dy, ds, inv), winner = best
            out["searched"], out["z_searched"] = answer(*winner)
            out["hyp"] = dict(dyaw=dy, dscale=ds, inverted=inv, z_map=z_)
        out["t_search"] = time.time() - t2
        out["n_hyp"], out["n_versions"] = len(pool), nv[0]
        return out
