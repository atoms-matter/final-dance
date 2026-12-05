"""DINOv2 token ranker: the map as one continuous sheet of tokens, the photo slid over it.

Part A, once per map                       Part B, per photo
  322 px reads, keep the central 12 x 12     frozen DINOv2-B block 9 value tokens, same PCA
  frozen DINOv2-B block 9 value tokens       centred correlation over the 5 km circle
  PCA 768 -> 128, fp16, optional disk        robust re-rank of the 200 best spots
  chunks (Store)                             heading / scale / polarity search (Locator.locate)

Evidence for each choice: Nadir-spider/coarse-final/README.md.
"""
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from coarse.common import HIT_M, PRIOR_M, level_of, mpp_of, nms_cells
from coarse.photo import canvas_of, load_frame

SHARED_BLOCKS = 7   # blocks 1-7 are the same in stock DINOv2, BoQ and MegaLoc (tools/pack_weights.py checks this)
BUILD_BATCH = 8     # map reads per DINO call while building the map
INT8_SCALE = 127.0  # tokens are unit length, so this never clips; a larger scale clipped tokens and moved scores more
STAT_SAMPLE = 200000  # tokens sampled for the map's mean and spread
TILE = 256          # FFT tile side in tokens; larger only if the photo needs it
FFT_CHUNK = 8       # token channels per FFT step; each step holds a few full-size transforms in memory
CELL_VALID, MIN_CELLS = 0.7, 20     # share of a cell that must be real pixels; fewest cells a position may score on
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)     # ImageNet normalisation, as DINOv2 expects

DEFAULTS = dict(
    hub="dinov2_vitb14", facet="v9", dims=128,
    top_robust=200, robust_q=0.5,
    hyp_yaw=[-30, -20, -10, 0, 10, 20, 30], hyp_scale=[0.87, 0.93, 1.0, 1.07, 1.15],
    ref_yaw=[-5, 0, 5], ref_scale=[0.95, 1.0, 1.05], polarity=True,
    search="always",      # always | off   (the gate is applied afterwards by report.py, with a cut-off fitted on train)
    n_out=20,
    batch=8,              # photo versions per DINO call; cheap at 320 x 256 photos
    fft_cache=True,       # keep the map's FFT for the whole photo: 40% faster on the finest level for about 1.5 GB more memory
    corr_batch=8,         # photo versions correlated in one pass over the map's FFT: each pass reads it once (about 2.7 GB at 100 m), for all of them
    # The two below change results, so they are off until a real-data A/B (bench/ab_report.py) says they are safe.
    drop_blank=None,      # None = off. An int r >= 0: photo canvases leave out of DINO every token with no photo pixel within r cells. A canvas is
                          # sized for any heading, so the photo covers only ~40% of it: ~2x less DINO work. The kept tokens no longer attend to the blank
                          # border, so their values change; the dropped ones were never scored (the valid-token mask is a subset of the kept ones).
    polarity_from="all",  # all | reported | yaw: which photo versions are searched both ways up (86 versions per photo with all).
                          # reported: only the reported view; the better polarity is searched alone (44 versions). On fake data with a 20 deg heading
                          # error the two polarities score alike there and the pick was wrong for 3 of 8 photos.
                          # yaw: all 7 headings at scale 1 both ways up, then the other scales and the refinement in the winner's polarity (50).
)


class Reads(torch.utils.data.Dataset):
    def __init__(self, scene, xy, px, mpp):
        self.scene, self.xy, self.px, self.mpp = scene, xy, px, mpp

    def __len__(self):
        return len(self.xy)

    def __getitem__(self, i):
        a, v = self.scene.window(self.xy[i][0], self.xy[i][1], self.px, self.mpp)
        return torch.from_numpy(a), torch.from_numpy(v.astype(np.float32))[None]


LORA_ALPHA = 2.0   # training scale (run.py Lora: base(x) + alpha * up(down(x)))


def merge_lora(net, lora, alpha=LORA_ALPHA):
    """Copy of the ViT with each LoRA folded into its weight: W' = W + alpha * up @ down. lora: {"blocks.<i>.<path>.down.weight": ...}."""
    net = copy.deepcopy(net)
    downs = {k[: -len(".down.weight")]: v for k, v in lora.items() if k.endswith(".down.weight")}
    for name, down in downs.items():
        up = lora[name + ".up.weight"]
        layer = net.get_submodule(name)
        with torch.no_grad():
            layer.weight += alpha * (up.float() @ down.float()).to(layer.weight.dtype).to(layer.weight.device)
    return net.eval().requires_grad_(False)


class _Done(Exception):
    """Raised by the qkv hook of the last block needed: the rest of that block (attention, MLP) is never used."""


def half_weights(net):
    """Linear and conv weights (and biases) stored in fp16. On the GPU the network only runs under autocast, which casts exactly these to fp16 on every
    call: for the 8 blocks the token search uses, ~57 M weights read in fp32 and written in fp16 per call (~0.34 GB, ~3-4 ms on an Orin NX at
    102 GB/s; 11 calls per photo). Stored in fp16, autocast's cast is a no-op and the arithmetic is the same (the same round-to-nearest cast,
    done once). LayerNorm, LayerScale and the cls / position tokens stay fp32, as autocast keeps them. Only for a network run under CUDA autocast:
    on the CPU autocast is off and fp16 weights would change the arithmetic. -> net"""
    for m in net.modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)):
            m.half()
    return net


def _attention(at, x, mask):
    """DINOv2's Attention.forward (dinov2/layers/attention.py), with a key mask: (B, 1, 1, L) bool, True = may be attended to, or None."""
    B, N, C = x.shape
    q, k, v = (t.transpose(1, 2) for t in torch.unbind(at.qkv(x).reshape(B, N, 3, at.num_heads, C // at.num_heads), 2))
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return at.proj(x.transpose(1, 2).reshape(B, N, C))


class Dino:
    """Facets of a DINO ViT. A facet is v/k/q (raw value/key/query) or t (block output) plus a 1-based block number.
    lora: path to a training checkpoint (ckpt.pt with "lora" and "pca"), e.g. token-search-final/ckpt.pt. The LoRA is merged
    into a copy of the network that makes the token-search tokens (photo and map side); trunk() keeps the stock network,
    so BoQ and MegaLoc still get stock blocks 1-7. The checkpoint's PCA replaces the PCA fitted on the map (fixed_pca)."""
    win, cell, keep, margin_ok = 322, 14, 12, True

    def __init__(self, hub, facets, dev, net=None, lora=None, half=None, photo_lora=None, photo_lora_scale=1.0):
        """half: on a GPU, store the network's Linear / conv weights in fp16 (half_weights: same results, less memory traffic per call).
        None (default) = only for the network loaded here; a net passed in (the stand-in nets of the self-checks run their trunk outside autocast)
        is left alone unless half=True, which changes it in place. With a LoRA, both the stock net and the merged copy are stored in fp16
        (the merge is done in fp32 first, so the merged weights are the same as without half)."""
        self.dev, self.facets = dev, facets
        if half is None:
            half = net is None
        if net is None:
            # Offline: load the cached hub repo (TORCH_HOME/hub/facebookresearch_dinov2_main); PARAM nodes cannot reach GitHub.
            hub_dir = Path(torch.hub.get_dir())
            local = hub_dir / "facebookresearch_dinov2_main"
            if os.environ.get("NADIR_OFFLINE") == "1":
                for required in (local / "hubconf.py", hub_dir / "checkpoints" / f"{hub}_pretrain.pth"):
                    if not required.is_file():
                        raise FileNotFoundError(f"Offline DINOv2 asset missing: {required}")
            net = (torch.hub.load(str(local), hub, source="local") if local.is_dir()
                   else torch.hub.load("facebookresearch/dinov2:main", hub, trust_repo=True, skip_validation=True))
        self.net = net.to(dev).eval().requires_grad_(False)
        self.n = self.win // self.cell
        self.tnet, self.fixed_pca, self.lora = self.net, None, None
        if lora:
            ck = torch.load(lora, map_location="cpu", weights_only=True)
            assert ck.get("lora"), f"{lora}: no LoRA weights in this checkpoint"
            self.tnet = merge_lora(self.net, ck["lora"])
            self.fixed_pca = tuple(None if p is None else p.float().to(dev) for p in ck["pca"])
            self.lora = str(lora)
        elif photo_lora:
            # Coarse adapter W (MVP_Orin coarse_confidence_based_finetuning): a photo-side LoRA. Merged like a map LoRA, but the stock
            # token store and its PCA stay, so only the photos embedded through this object change. Off unless the config names it.
            ck = torch.load(photo_lora, map_location="cpu", weights_only=True)
            assert ck.get("photo_only") and ck.get("lora"), f"{photo_lora}: not a photo-side LoRA checkpoint"
            assert abs(float(ck.get("alpha", LORA_ALPHA)) - LORA_ALPHA) < 1e-9, "photo LoRA trained with another alpha"
            self.tnet = merge_lora(self.net, ck["lora"], alpha=LORA_ALPHA * float(photo_lora_scale))
            self.lora = f"photo:{photo_lora}@{float(photo_lora_scale):g}"
        if half and str(dev).startswith("cuda"):
            half_weights(self.net)
            if self.tnet is not self.net:
                half_weights(self.tnet)

    @staticmethod
    def prep(x):
        """uint8 (B, 1 or 3, H, W) -> normalised float (B, 3, H, W)."""
        x = x.float() / 255
        x = x.expand(-1, 3, -1, -1) if x.shape[1] == 1 else x
        m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
        return (x - m) / s

    def trunk(self, x):
        """Normalised image -> tokens after the blocks every DINOv2-based model shares."""
        t = self.net.prepare_tokens_with_masks(x)
        for blk in self.net.blocks[:SHARED_BLOCKS]:
            t = blk(t)
        return t

    @torch.no_grad()
    def __call__(self, x, valid=None, ring=0):
        """uint8 (B, 1 or 3, H, W) -> {facet: (B, C, H / 14, W / 14) float32}.
        valid: optional (B, 1, H, W) mask of real pixels (photo canvases). Given, tokens with no real pixel within `ring` cells are left out of
        the network (sparse()); they come back as zeros. This changes the kept tokens (they no longer attend to the blank border)."""
        x = self.prep(x)
        if valid is not None:
            return self.sparse(x, valid, ring)
        if getattr(self, "trt", None) is not None and len(self.facets) == 1 and self.facets[0][0] in "qkv":
            return self._trt(x)
        vit, cap, hs = self.tnet, {}, []   # tnet = net with the LoRA merged (or net itself without one)
        need = sorted({int(f[1:]) - 1 for f in self.facets})
        # the last block needed: if only its q / k / v are wanted, stop it right after its qkv projection (about 9% of the network at block 9)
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

    def _trt(self, x):
        """__call__ through the TensorRT engine of blocks 1-9 (nadirx/trt.py, part dino): the patch embedding and position encoding in PyTorch,
        then the engine -> the facet. Off unless nadirx.trt.install set self.trt."""
        vit, f = self.tnet, self.facets[0]
        with torch.autocast("cuda", enabled=x.device.type == "cuda"):
            t = vit.prepare_tokens_with_masks(x)
        v = self.trt(t)[0]
        skip = 1 + getattr(vit, "num_register_tokens", 0)
        h, w = x.shape[2] // self.cell, x.shape[3] // self.cell
        return {f: v[:, skip:].float().transpose(1, 2).reshape(len(x), -1, h, w)}

    @torch.no_grad()
    def sparse(self, x, valid, ring=0):
        """__call__ on only the tokens of each image that have a real pixel within `ring` cells (plus cls / registers). The images of a batch keep
        different numbers of tokens: each is packed to the batch's longest, and the padding is masked out as attention keys, so an image's result does
        not depend on what it is batched with. Runs DINOv2's block steps itself (Block.forward in eval mode: x + ls1(attn(norm1 x)), then
        x + ls2(mlp(norm2 x))) and stops after the last block's qkv. q / k / v facets of one block only. Left-out tokens come back as zeros."""
        vit = self.tnet   # the LoRA-merged copy, as __call__
        blocks = {int(f[1:]) for f in self.facets}
        if len(blocks) != 1 or any(f[0] not in "qkv" for f in self.facets):
            raise ValueError(f"sparse() serves q / k / v facets of one block, not {self.facets}")
        last = blocks.pop() - 1
        h, w = x.shape[2] // self.cell, x.shape[3] // self.cell
        cov = F.max_pool2d(valid.float(), self.cell)                 # 1 where a cell has any real pixel
        if ring > 0:
            cov = F.max_pool2d(cov, 2 * ring + 1, 1, ring)
        keep = [k.nonzero()[:, 0] for k in cov.flatten(1) > 0]
        with torch.autocast("cuda", enabled=x.device.type == "cuda"):
            t = vit.prepare_tokens_with_masks(x)
            B, n_all, C = t.shape
            s = n_all - h * w                                         # cls + register tokens, ahead of the patch tokens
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
    """sample (N, C) -> (mean (C), comps (C, dims), None). The third slot is kept for the pca.pt format; nothing fills or reads it."""
    mu = sample.mean(0)
    if sample.shape[1] <= dims:
        return mu, None, None
    _, _, V = torch.pca_lowrank(sample - mu, q=dims, center=False, niter=4)
    return mu, V, None


PCA_FIT_READS = 512     # map reads, spread evenly over the whole level, that the map-wide PCA is fitted on (pca_fit map_wide)
PCA_MIN_TOKENS = 2000   # fewer real-ground tokens than this in those reads: fit on all their tokens instead (and say so)


def pca_reads(scene, ext, mpp, n_reads=PCA_FIT_READS):
    """Top-left corners of n_reads reads spread evenly (row-major stride) over the level's whole read grid, the same grid read_rows walks."""
    b, s, n, keep = scene.b, ext.cell * mpp, ext.n, ext.keep
    start = (n - keep) // 2
    H, W = grid_size(scene, ext, mpp)
    rows, cols = int(math.ceil(H / keep)) + 1, int(math.ceil(W / keep)) + 1
    idx = sorted(set(np.linspace(0, rows * cols - 1, min(n_reads, rows * cols)).round().astype(int).tolist()))
    return [(b.left + ((k % cols) * keep - start) * s, b.top - ((k // cols) * keep - start) * s) for k in idx]


def fit_map_pca(scene, ext, mpp, dims, facet, workers=0, n_reads=PCA_FIT_READS, seed=0, log=print):
    """audit 5 Dec (P4.5): the stock PCA fitted on tokens of real ground from the whole map, not on the first batch of reads (the map's
    top-left edge, which on d1 is all blank fill). Reads spread evenly over the level; only the kept centre tokens of each read whose cell is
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
        pca = fit_pca(sample, dims)
    info = dict(mode="map_wide", mpp=mpp, reads=len(xy), tokens_fit=len(sample), real_ground_share=nval / max(1, ntot), fallback_all_tokens=fallback,
                seed=seed)
    log(f"map-wide PCA at {mpp:.3f} m/px: {len(xy)} reads, {nval}/{ntot} tokens on real ground, fitted on {len(sample)}")
    return pca, info


def first_batch_share(scene, ext, mpp):
    """Share of real map in the reads the first_batch PCA is fitted on (the first 32 reads of the level), for the record."""
    b, s, n, keep = scene.b, ext.cell * mpp, ext.n, ext.keep
    start = (n - keep) // 2
    cols = int(math.ceil(grid_size(scene, ext, mpp)[1] / keep)) + 1
    xy = [(b.left + (j * keep - start) * s, b.top - (0 - start) * s) for j in range(min(32, cols))]
    return float(np.mean([scene.window(x, y, ext.win, mpp)[1].mean() for x, y in xy]))


def save_pca(path, pca):
    torch.save(tuple(None if p is None else p.cpu() for p in pca), path)


def project(t, pca):
    """(B, C, h, w) -> PCA space, unit length."""
    mu, V, _ = pca
    x = t.permute(0, 2, 3, 1) - mu
    if V is not None:
        x = x @ V
    return F.normalize(x, dim=-1).permute(0, 3, 1, 2)


def grid_size(scene, ext, mpp):
    b, s = scene.b, ext.cell * mpp
    return int(math.ceil((b.top - b.bottom) / s)), int(math.ceil((b.right - b.left) / s))


def read_rows(scene, ext, mpp, dims, pcas, workers, facet, only=None):
    """Map tokens, one row of reads at a time, so a build never has to hold a whole level.
    Yields (first token row, tokens (C, hh, W) fp16, share of real pixels per token (1, hh, W)). Cell (r, c) covers
    [x0 + c s, x0 + (c + 1) s] east and [y0 - (r + 1) s, y0 - r s] north. only: the read rows to make (None = all), for a split build."""
    b, s, n, keep = scene.b, ext.cell * mpp, ext.n, ext.keep
    start = (n - keep) // 2
    H, W = grid_size(scene, ext, mpp)
    rows, cols = int(math.ceil(H / keep)) + 1, int(math.ceil(W / keep)) + 1
    ij = [(i, j) for i in (range(rows) if only is None else only) for j in range(cols)]
    xy = [(b.left + (j * keep - start) * s, b.top - (i * keep - start) * s) for i, j in ij]
    dl = torch.utils.data.DataLoader(Reads(scene, xy, ext.win, mpp), batch_size=32, num_workers=workers, prefetch_factor=4 if workers else None)
    k = 0
    for a, v in dl:     # batches of 32 reads: the PCA is fitted on the first batch
        t = torch.cat([ext(a[i:i + BUILD_BATCH].to(ext.dev))[facet] for i in range(0, len(a), BUILD_BATCH)])
        val = F.avg_pool2d(v, ext.cell)[:, :, start:start + keep, start:start + keep]
        if facet not in pcas:   # the LoRA's own PCA if there is one (the LoRA was trained with it), else fitted on this map
            pcas[facet] = ext.fixed_pca if getattr(ext, "fixed_pca", None) is not None else fit_pca(t.permute(0, 2, 3, 1).flatten(0, 2)[:: 3].float(), dims)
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
    """Map tokens for one map and one level: M (C, H, W) fp16, V (1, H, W), x0 / y0 of the top-left corner (map CRS), s metres per token,
    mean / std of the tokens (for centring). build() holds the level in memory; write() streams it to disk and load_crop() reads part of it back."""

    CHUNK = 144   # tokens per chunk side: about 1 km at the finest level; a multiple of a read's 12 kept tokens

    def __init__(self, M, V, x0, y0, s, mean, std):
        self.M, self.V, self.x0, self.y0, self.s, self.mean, self.std = M, V, x0, y0, s, mean, std

    def dense(self, dev):
        """Tokens as float32 on dev. A crop read from disk stays int8 until here, so the CPU never converts it (seconds on a Jetson core) and the
        copy to the device is half the size; the values are those the fp16 crop had (int8 / scale, rounded to fp16)."""
        M = self.M.to(dev)
        if M.dtype == torch.int8:
            M = (M.float() / INT8_SCALE).half()
        return M.float()

    @classmethod
    def build(cls, scene, ext, level, pcas, workers, log, facet):
        t0, mpp = time.time(), mpp_of(level)
        H, W = grid_size(scene, ext, mpp)
        M, V = None, torch.zeros(1, H, W)
        for r, T, U in read_rows(scene, ext, mpp, DEFAULTS["dims"], pcas, workers, facet):
            M = torch.zeros(T.shape[0], H, W, dtype=torch.float16) if M is None else M
            M[:, r:r + T.shape[1]], V[:, r:r + T.shape[1]] = T, U
        V = (V >= CELL_VALID).float()
        keep = V[0].flatten().nonzero()[:, 0]      # sample by index: M[:, v] would copy the whole level first
        sub = M.flatten(1)[:, keep[:: max(1, len(keep) // STAT_SAMPLE)]].float().T
        log(f"grid {mpp:.3f} m/px: {H} x {W} cells, {time.time() - t0:.0f} s")
        return cls(M, V, scene.b.left, scene.b.top, ext.cell * mpp, sub.mean(0), sub.std(0).clamp(min=1e-4))

    @classmethod
    def n_bands(cls, scene, ext, level):
        """Bands of CHUNK token rows in one level: the unit a split build shares out."""
        return math.ceil(grid_size(scene, ext, mpp_of(level))[0] / cls.CHUNK)

    @classmethod
    def write(cls, d, scene, ext, level, pcas, workers, log, facet, bands=None):
        """Build one level straight to disk, holding one band of CHUNK token rows at a time. Layout: one .npy per CHUNK x CHUNK block
        (tokens int8 to halve the disk use, valid uint8) + meta.json + pca.pt, which photos need to match these tokens. -> (H, W, C, s).
        bands: only these bands (a shard of a split build, each leaves band_<b>.done; done ones are skipped), and no meta.json: finish()
        writes it once every band is there. None = every band, then finish()."""
        t0, mpp, k = time.time(), mpp_of(level), cls.CHUNK
        assert k % ext.keep == 0
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        H, W = grid_size(scene, ext, mpp)
        if bands is not None:
            assert facet in pcas, ("a split build needs a fixed PCA (a PCA fitted on the first batch would differ between shards): build the stock "
                                   "store with preprocess_cfg pca_fit map_wide, whose prep stage fits and saves it first")
        todo = [b for b in (range(cls.n_bands(scene, ext, level)) if bands is None else bands) if not (d / f"band_{b}.done").exists()]
        per = k // ext.keep
        only = [i for b in todo for i in range(b * per, min((b + 1) * per, math.ceil(H / ext.keep)))]
        band = vb = None
        for r, T, U in read_rows(scene, ext, mpp, DEFAULTS["dims"], pcas, workers, facet, only):
            if not (d / "pca.pt").exists():     # audit 5 Dec: saved as soon as it exists, so a resumed level reloads it (was: only at finish)
                save_pca(d / "pca.pt", pcas[facet])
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
                (d / f"band_{top // k}.done").write_text("")
        del band
        log(f"grid {mpp:.3f} m/px: {len(todo)} band(s) of {cls.n_bands(scene, ext, level)} built, {time.time() - t0:.0f} s")
        return cls.finish(d, scene, ext, level, pcas, log, facet) if bands is None else None

    @classmethod
    def finish(cls, d, scene, ext, level, pcas, log, facet):
        """meta.json + pca.pt of a level whose bands are all on disk (stats read back from the chunks). -> (H, W, C, s)."""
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
        """Mean / std of the same token sample build() takes (every step-th valid token, row by row), read back from the chunks."""
        k = cls.CHUNK
        step, seen, out = max(1, int(V.sum(dtype=np.int64)) // STAT_SAMPLE), 0, []
        for top in range(0, V.shape[0], k):
            rr, cc = V[top:top + k].nonzero()
            pick = (seen + np.arange(len(rr))) % step == 0
            seen += len(rr)
            rr, cc = rr[pick], cc[pick]
            part = np.empty((len(rr), C), np.float16)      # int8 values, scaled back below
            for j in np.unique(cc // k):
                w = cc // k == j
                part[w] = np.load(d / f"m_{top // k}_{j}.npy", mmap_mode="r")[:, rr[w], cc[w] - j * k].T
            out.append(part)
        sub = torch.from_numpy(np.concatenate(out)).float() / INT8_SCALE
        return sub.mean(0), sub.std(0).clamp(min=1e-4)

    @staticmethod
    def load_pca(d, dev):
        return torch.load(Path(d) / "pca.pt", map_location=dev)

    @classmethod
    def load_crop(cls, d, px, py, radius):
        """Only the chunks that overlap the square around (px, py) of half-side `radius` (m) -> a Store for that crop."""
        d = Path(d)
        m = json.load(open(d / "meta.json"))
        k, s = m["chunk"], m["s"]
        r0 = max(0, int((m["y0"] - py - radius) / s) // k)
        r1 = min((m["H"] - 1) // k, int((m["y0"] - py + radius) / s) // k)
        c0 = max(0, int((px - radius - m["x0"]) / s) // k)
        c1 = min((m["W"] - 1) // k, int((px + radius - m["x0"]) / s) // k)
        if r1 < r0 or c1 < c0:
            return None
        h, w = min((r1 + 1) * k, m["H"]) - r0 * k, min((c1 + 1) * k, m["W"]) - c0 * k
        M, V = np.empty((m["C"], h, w), np.int8), np.empty((h, w), np.float32)      # int8 as stored: Store.dense converts it on the device
        for i in range(r0, r1 + 1):
            for j in range(c0, c1 + 1):
                a = np.load(d / f"m_{i}_{j}.npy")
                y, x = (i - r0) * k, (j - c0) * k
                M[:, y:y + a.shape[1], x:x + a.shape[2]] = a
                V[y:y + a.shape[1], x:x + a.shape[2]] = np.load(d / f"v_{i}_{j}.npy")
        return cls(torch.from_numpy(M), torch.from_numpy(V)[None], m["x0"] + c0 * k * s, m["y0"] - r0 * k * s, s, torch.tensor(m["mean"]), torch.tensor(m["std"]))


def correlate(P, m, fft, fft_valid):
    """(C, n, n), (1, n, n), MapFFT of the map tokens, MapFFT of the valid mask -> score (H', W') for kernel top-left at (i - pad, j - pad); invalid = nan.
    Always by FFT: direct convolution took 25x longer on a crop of 432 tokens."""
    return correlate_many([P], [m], fft, fft_valid)[0]


def correlate_many(Ps, ms, fft, fft_valid):
    """correlate for several photo versions, in passes of fft.group versions over the map's FFT."""
    out = []
    for S, den, m in zip(fft.many([P * m for P, m in zip(Ps, ms)]), fft_valid.many(ms), ms):
        den = den.round()
        S = S / den.clamp(min=1)
        S[den < max(MIN_CELLS, 0.5 * m.sum().item())] = float("nan")
        out.append(S)
    return out


class MapFFT:
    """FFT correlation against one map crop, in tiles (overlap-save). The photo is far smaller than the crop, so padding each of its channels to the crop's
    full size wasted most of the time: tiles keep those FFTs small. With cache on, the map's tiles are transformed once and shared by every photo version.

    many() correlates several photo versions in one pass: at every frequency, (versions x channels) @ (channels x tiles), one batched matrix product.
    One version at a time read the whole cached transform (about 2.7 GB at 100 m) about three times per version, so memory traffic, not arithmetic,
    set the time: about 9 GB per version, 86 versions per photo. A pass now reads it once for `group` versions. Same sums, in another order."""

    def __init__(self, M, cache=True, group=8):
        self.M, self.cache, self.group, self.pad, self.f = M, cache, max(1, int(group)), -1, None

    def _tiles(self, i, c=FFT_CHUNK):
        """Transform of channels i to i + c, laid out for the batched product: (T * (T / 2 + 1), c, tiles)."""
        x = F.pad(self.M[i:i + c], (self.pad, self.pad_w, self.pad, self.pad_h))
        f = torch.fft.rfft2(x.unfold(1, self.T, self.B).unfold(2, self.T, self.B).flatten(1, 2))
        return f.permute(2, 3, 0, 1).reshape(-1, f.shape[0], f.shape[1])

    def _prepare(self, pad):
        H, W = self.M.shape[1:]
        self.f = None
        self.pad = int(pad * 1.25) + 1    # shortcut: room for the largest search scale, so one transform serves them all; a larger kernel redoes it
        self.T = TILE
        while self.T < 2 * self.pad:
            self.T *= 2
        self.B = self.T - self.pad        # each tile yields this many correct output rows and columns
        self.ny, self.nx = -(-(H + self.pad) // self.B), -(-(W + self.pad) // self.B)
        self.pad_h, self.pad_w = (self.ny - 1) * self.B + self.T - self.pad - H, (self.nx - 1) * self.B + self.T - self.pad - W
        if self.cache:
            self.f = torch.empty(self.T * (self.T // 2 + 1), len(self.M), self.ny * self.nx, dtype=torch.complex64, device=self.M.device)
            for i in range(0, len(self.M), FFT_CHUNK):
                self.f[:, i:i + FFT_CHUNK] = self._tiles(i)

    def __call__(self, K, pad):
        """(C, n, n), n - 1 -> the same as F.conv2d(M[None], K[None], padding=n - 1)[0, 0]."""
        assert pad == K.shape[-1] - 1
        return self.many([K])[0]

    def many(self, Ks):
        """Kernels (C, n_i, n_i), sizes may differ -> list of F.conv2d(M[None], K_i[None], padding=n_i - 1)[0, 0]."""
        H, W = self.M.shape[1:]
        pads = [K.shape[-1] - 1 for K in Ks]
        if max(pads) > self.pad:
            self._prepare(max(pads))
        T, P, C, out = self.T, self.T * (self.T // 2 + 1), len(self.M), []
        step = C if self.cache else FFT_CHUNK      # without the cache, the map's tiles are transformed a few channels at a time, once per pass
        for g in range(0, len(Ks), self.group):
            grp, acc = Ks[g:g + self.group], 0
            for i in range(0, C, step):
                c = min(step, C - i)
                k = torch.empty(P, len(grp), c, dtype=torch.complex64, device=self.M.device)
                for j, K in enumerate(grp):
                    for a in range(i, i + c, FFT_CHUNK):        # a few channels at a time keeps the transient small
                        b = min(a + FFT_CHUNK, i + c)
                        k[:, j, a - i:b - i] = torch.fft.rfft2(K[a:b].flip((1, 2)), s=(T, T)).permute(1, 2, 0).reshape(P, b - a)
                m = self.f[:, i:i + c] if self.cache else self._tiles(i, c)
                acc = acc + torch.bmm(k, m)                    # (P, versions, tiles)
            del k
            y = torch.fft.irfft2(acc.reshape(T, T // 2 + 1, len(grp), -1).permute(2, 3, 0, 1), s=(T, T))[:, :, self.pad:, self.pad:]
            y = y.reshape(len(grp), self.ny, self.nx, self.B, self.B).permute(0, 1, 3, 2, 4).reshape(len(grp), self.ny * self.B, self.nx * self.B)
            out += [y[j, :H + p, :W + p] for j, p in enumerate(pads[g:g + self.group])]
        return out


RUNMAX_MIN = 17     # window side from which peaks() uses runmax() instead of max_pool2d (same values; set very high to force max_pool2d)


def runmax(x, r, dim=-1):
    """Max over a window of 2r + 1 along `dim`, cells beyond the ends ignored: the values max_pool1d(2r + 1, stride 1, padding r) gives, in
    log2(2r + 1) + 1 element-wise maxima whatever the window (doubling: after step j each cell holds the max of the 2^j cells from it; the window is
    two such runs that overlap, and a max does not mind the overlap). max_pool reads 2r + 1 cells per output: 129 for CFOG's NMS at 2 m, the 72% of
    CFOG time in the CPU profile. Only element-wise work, so it suits the GPU too (a first version with cummax was 4-11x slower than max_pool2d on
    an A100 at windows 37 / 65: CUDA's scan is slow on short runs)."""
    w, d = 2 * r + 1, dim % x.dim()
    n = x.shape[d]
    m = F.pad(x, [0, 0] * (x.dim() - 1 - d) + [r, r], value=float("-inf"))
    k = 1
    while 2 * k <= w:
        L = m.shape[d]
        m = torch.maximum(m.narrow(d, 0, L - k), m.narrow(d, k, L - k))      # m[i] = max of the 2k padded cells from i
        k *= 2
    return torch.maximum(m.narrow(d, 0, n), m.narrow(d, w - k, n))           # [i, i + w) = [i, i + k) + [i + w - k, i + w)


def peaks(S, allow, nms, k):
    """-> ix (k), iy (k), values (k): non-maximum-suppressed best cells among the allowed ones."""
    Z = S.nan_to_num(-1e9).where(allow, torch.tensor(-1e9, device=S.device))
    w = 2 * nms + 1     # rows then columns: same result as one square pool, about 30x faster for wide windows
    if w >= RUNMAX_MIN:
        mp = runmax(runmax(Z, nms, -1), nms, -2)       # a maximum is exact, so this matches the max_pool2d below value for value
    else:
        mp = F.max_pool2d(F.max_pool2d(Z[None, None], (1, w), 1, (0, nms)), (w, 1), 1, (nms, 0))[0, 0]
    v, ix = (Z.where(Z == mp, torch.tensor(-1e9, device=S.device))).flatten().topk(min(k, Z.numel()))
    ok = v > -1e8
    return ix[ok] % S.shape[1], ix[ok] // S.shape[1], v[ok]


def peak_coordinates(xx, yy, ix, iy):
    """Transfer the ranked (x, y) coordinates to the host in one batch."""
    return [tuple(point) for point in torch.stack((xx[iy, ix], yy[iy, ix]), dim=1).tolist()]


def windows_at(M, ys, xs, n, pad):
    """Map windows of the kernel at candidate cells -> (K, C, n, n), zero outside the crop. (A one-gather version was 1.81x on a full A100 but
    0.36x at Orin size, 4 SMs: job 801821. The slice copies stay.)"""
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
    """(C, h, w) -> tokens minus the map's average token, unit length."""
    return F.normalize(T.permute(1, 2, 0) - mu, dim=-1).permute(2, 0, 1)


class Locator:
    def __init__(self, ext, pcas, facet, dev, cfg=None):
        if facet not in pcas and getattr(ext, "fixed_pca", None) is not None:
            pcas[facet] = ext.fixed_pca
        self.ext, self.pcas, self.facet, self.dev = ext, pcas, facet, dev
        self.cfg = {**DEFAULTS, **(cfg or {})}

    def _embed(self, jobs):
        """B2: jobs of (canvas, mask, invert) -> one (PCA tokens (C, n, n), valid-token mask (1, n, n)) each, in order. Same-size canvases share a DINO call."""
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
                else:                                     # old: the whole canvas, so the blank border becomes 255
                    x[inv] = 255 - x[inv]
                drop = self.cfg["drop_blank"]
                feats = self.ext(x) if drop is None else self.ext(x, valid=m, ring=int(drop))
                P = project(feats[self.facet], self.pcas[self.facet])
                mk = (F.avg_pool2d(m, self.ext.cell) >= CELL_VALID).float()
                for b, i in enumerate(part):
                    out[i] = P[b], mk[b]
        return out

    def _geometry(self, st, n, px, py):
        """Score-map cell -> map coordinates of the photo centre, and the 5 km circle mask."""
        pad, s = n - 1, st.s
        jj = st.x0 + (torch.arange(st.M.shape[2] + pad, device=self.dev).float() - pad + n / 2) * s
        ii = st.y0 - (torch.arange(st.M.shape[1] + pad, device=self.dev).float() - pad + n / 2) * s
        yy, xx = torch.meshgrid(ii, jj, indexing="ij")
        return xx, yy, torch.hypot(xx - px, yy - py) <= PRIOR_M

    def _robust(self, Pc, mk, S, Mc, allow, n, nms):
        """B5: re-rank the best spots of the centred score map S by the mean of their better half of token matches."""
        ix, iy, _ = peaks(S, allow, nms, self.cfg["top_robust"])
        if not len(ix):
            return None
        rs = torch.cat([rerank_robust(Pc, mk, windows_at(Mc, iy[i:i + 25], ix[i:i + 25], n, n - 1), self.cfg["robust_q"]) for i in range(0, len(ix), 25)])
        order = rs.argsort(descending=True)
        z = float((rs[order[0]] - rs.mean()) / rs.std().clamp(min=1e-9)) if len(rs) > 1 else 0.0
        return ix[order], iy[order], z

    def locate(self, f, scene, st, px, py, err_cfg=None):
        """One photo against one map crop. -> dict with the reported-metadata answer, the searched answer, timings.
        Each answer: list of (x, y) map coordinates, best first, and its confidence z."""
        err_cfg = err_cfg or {}
        t0 = time.time()
        mpp = mpp_of(level_of(f["gsd"]))
        dev = self.dev
        V, mu = st.V.to(dev), st.mean.to(dev)
        Mc = st.dense(dev)              # always a new float tensor, so the in-place steps leave the store alone
        Mc -= mu[:, None, None]
        Mc /= Mc.norm(dim=0, keepdim=True).clamp(min=1e-12)
        fft, fft_valid = (MapFFT(a, self.cfg["fft_cache"], self.cfg["corr_batch"]) for a in (Mc, V))
        nms = nms_cells(st.s, self.cfg.get("nms_round", "floor"))
        out = dict(t_load=0.0)
        img = load_frame(f["path"], f["cam"])
        north = scene.north_az(float(f["lat"]), float(f["lon"]))
        geo, nv = {}, [0]

        def embed(jobs):
            nv[0] += len(jobs)          # photo versions through DINO (and correlation): the search's cost, recorded as n_versions
            return self._embed(jobs)

        def canvas(dy=0.0, ds=1.0):
            return canvas_of(f, img, north, mpp, self.ext.cell, err_cfg, dy, ds)

        def geometry(n):
            if n not in geo:
                geo[n] = self._geometry(st, n, px, py)
            return geo[n]

        def score(P, mk):
            """B4: centred correlation over the circle."""
            Pc = _centre(P, mu)
            return Pc, mk, correlate(Pc, mk, fft, fft_valid)

        def scores(jobs):
            """score() for each (P, mk), in order, computed fft.group at a time: only one pass's score maps are held at once."""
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

        # reported metadata
        P, mk = embed([(*canvas(), False)])[0]
        t1 = time.time()
        reported = score(P, mk)
        out["reported"], out["z_reported"] = answer(*reported)
        out["t_tokens"], out["t_reported"] = t1 - t0, time.time() - t1
        if self.cfg["search"] == "off":
            out["n_versions"] = nv[0]
            return out

        # B6: heading / scale hypotheses scored by the peak's z on the centred score map (the tested hyp / hyp_ref rule)
        t2 = time.time()
        pols = (False, True) if self.cfg["polarity"] else (False,)
        done = {(0.0, 1.0, False): reported}      # versions already scored: the reported one (and its inverse with polarity_from="reported")
        state = dict(pool=[], best=None)          # the sweep's scored versions and its winner (kept in a dict so _scale_sweep can replace them)

        def zmap(Pc, Sh):
            """The peak's z on a centred score map, over the circle; None if fewer than 2 cells could be scored."""
            _, _, allow = geometry(Pc.shape[-1])
            fin = Sh[allow & ~Sh.isnan()]
            if len(fin) < 2:
                return None
            return float((Sh.nan_to_num(-1e9).where(allow, torch.tensor(-1e9, device=dev)).max() - fin.mean()) / fin.std().clamp(min=1e-9))

        mode = self.cfg["polarity_from"] if self.cfg["polarity"] else "all"
        if mode not in ("all", "reported", "yaw"):
            raise ValueError(f"polarity_from: all | reported | yaw, not {mode!r}")
        if mode == "reported":
            done[(0.0, 1.0, True)] = score(*embed([(*canvas(), True)])[0])
            zs = {inv: zmap(done[(0.0, 1.0, inv)][0], done[(0.0, 1.0, inv)][2]) for inv in (False, True)}
            pols = (zs[True] is not None and (zs[False] is None or zs[True] > zs[False]),)
            out["polarity_pick"] = dict(inverted=pols[0], z_normal=zs[False], z_inverted=zs[True])

        def hyp(pairs):
            keys = [(dy, ds, inv) for dy, ds in pairs for inv in pols]
            canvases = {p: canvas(*p) for p in pairs}
            new = [k for k in keys if k not in done]
            scored = scores(embed([(*canvases[k[:2]], k[2]) for k in new]))      # in the order of `new`, so `keys` order is kept below
            for k in keys:
                Pc, mkh, Sh = done[k] if k in done else next(scored)
                z = zmap(Pc, Sh)
                if z is None:
                    continue
                state["pool"].append((z, *k))
                if state["best"] is None or z > state["best"][0][0]:
                    state["best"] = state["pool"][-1], (Pc, mkh, Sh)

        grid = [(float(dy), float(ds)) for dy in self.cfg["hyp_yaw"] for ds in self.cfg["hyp_scale"]]
        if mode == "yaw":
            # every heading at the scale nearest 1, both ways up; then the other scales and the refinement in the winner's polarity only
            mid = min(self.cfg["hyp_scale"], key=lambda s: abs(s - 1.0))
            first = [p for p in grid if p[1] == float(mid)]
            hyp(first)
            if state["pool"]:       # audit 5 Dec: read state (this read the locals pool / best before they were assigned: UnboundLocalError)
                b0 = state["best"][0]
                pols = (b0[3],)
                out["polarity_pick"] = dict(inverted=pols[0], z=b0[0], at=dict(dyaw=b0[1], dscale=b0[2]))
            hyp([p for p in grid if p not in first])
        else:
            hyp(grid)
        self._scale_sweep(out, state, hyp, answer)
        pool, best = state["pool"], state["best"]
        if pool:
            b = best[0]
            if mode != "all":
                pols = (b[3],)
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

    def _scale_sweep(self, out, state, hyp, answer):
        """One extra sweep at a single scale the caller predicts from this frame's own row and a terrain model
        (cfg predict_seed_scale: a callable seed map point -> height ratio, or None). The predicted sweep runs on its
        own, not as one more competing version, so it has to win on its own evidence; when it finds nothing the reported
        answer and the seed sweep stand and predict(None) records the attempt. Needs the one-scale sweep: with a scale
        grid or a refinement the "second sweep" would not be a single hypothesis. Default off (no callable in cfg)."""
        predict = self.cfg.get("predict_seed_scale")
        if predict is None:
            return
        if self.cfg["hyp_scale"] != [1.0] or self.cfg["ref_yaw"] != [0] or self.cfg["ref_scale"] != [1.0] or (
                self.cfg["polarity"] and self.cfg["polarity_from"] != "all"):
            raise ValueError("predict_seed_scale needs hyp_scale [1.0], ref_yaw [0], ref_scale [1.0] and polarity_from 'all'")
        seeds = (answer(*state["best"][1])[0] if state["best"] else []) or out.get("reported") or []
        scale = predict(seeds[0]) if seeds else None
        if scale is None or float(scale) == 1.0:
            return
        seed = state["best"], state["pool"]
        seed_z = seed[0][0][0] if seed[0] else None
        state["best"], state["pool"] = None, []
        hyp([(float(dy), float(scale)) for dy in self.cfg["hyp_yaw"]])
        out["scale_expansions"] = out.get("scale_expansions", 0) + 1
        pred_z = state["best"][0][0] if state["best"] else None
        gain = float(self.cfg.get("predict_seed_scale_min_z") or 0.0)
        # the predicted sweep replaces the seed when it finds anything (the arm as first ported); with
        # predict_seed_scale_min_z > 0 it must instead beat the seed's peak z by that margin
        if (not out.get("reported") and (state["best"] is None or not answer(*state["best"][1])[0])) or (
                gain > 0.0 and seed_z is not None and (pred_z is None or pred_z < seed_z + gain)):
            state["best"], state["pool"] = seed
            predict(None)
