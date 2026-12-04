"""Lean CFOG ranker: Cfog.locate with its overheads removed, plus a per-section timer.

CfogLean(dev, fused=True, impl="lean_num", profile=False, **opts).locate(f, scene, folder, px, py, err_cfg, dyaw, dscale) returns what Cfog.locate returns
({"cfog_fine" | "cfog_coarse" | "struct": (spots best first, z)}). After a call `.timings` holds seconds per section (see SECTIONS) summed over the three
checks, `.info` one dict per check (gsd, crop n, FFT size, channels, ...). Timings are host wall time; with profile=True the device is synchronised
around every section so they are device-accurate (slower overall: do not leave it on). The normal path adds no synchronisation.

VERSIONS (impl):
  orig        Cfog.locate re-written line for line with the section timer (the baseline; tests assert it equals Cfog.locate). EXACT (identical).
  lean        EXACT. The crop, the canvas (+ its erosion), the device copies and the circle `allow` are made once per scale and shared by cfog_fine and
              struct; no torch.cuda.empty_cache between checks; `allow` from the two 1-D coordinate vectors (same float32 values as the meshgrid
              version, no 2-D coordinate arrays); z statistics from masked float64 sums and peaks by block maxima (max_pool2d with indices) + neighbour
              test, no boolean compaction, nan_to_num, runmax passes, and one device-to-host transfer after the passes instead of ~5 syncs.
              Differences from orig: z agrees to ~1e-7 relative (float64 sums vs float32 mean/std); among cells with EXACTLY equal values inside one
              NMS block only the first is kept as a candidate (orig keeps all of them); ties are ordered by flat index.
  lean_rank   lean + P1 lever 1: the 9 CFOG channels projected onto their exact 7-dim span, the 8 structural channels onto their 6-dim span
              (31 -> 25 and 27 -> 21 FFTs). Equal to rounding (~1e-6). The structural query is projected with the MAP's basis and qsum is taken from the
              unprojected query (its own per-channel standardisation puts it in a different subspace).
  lean_num    lean_rank + P1 lever 4: query and mask spectra with the zero rows skipped in the first 1-D pass (rfft along rows then fft along columns),
              channel groups of `chunk` (4) multiplied and summed in one kernel pass (cuda_ops/v2_cfoglean.cu), the local-sum products / squares in batched
              kernel passes. Equal to rounding.
  lean_stride CHANGES RESULTS. lean_num with the variance terms on a stride-s grid (opt stride, default 4) by spectral folding, bilinearly interpolated
              back (CFOG: the whole variance; structural: S(sq) exact, only the channel-sum term interpolated). FFT size forced to a multiple of 2 s.
Options (all impl presets can be overridden): rank, num, stride, chunk, pow2_fft (None = cv2.getOptimalDFTSize as today, "23" = smallest 2^a 3^b,
"pow2"), empty_cache, share, fast_post, ncc ("full" default | "tiled" | "auto": the exact tiled masked NCC of cfog_ncc_v2; auto = tiled
only when the map crop side >= 4096 and the template side <= 160; ignored with stride). PRIOR_M / HIT_M are read from coarse.rankers.cfog at call time.
"""
import math
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import cuda_ops
from coarse.photo import canvas_of, load_frame
from coarse.rankers import cfog as CF
from cuda_ops import v2_cfoglean as VL

SECTIONS = ("load_frame", "canvas", "crop_read", "features", "rank_proj", "map_fft", "ncc", "allow", "peaks", "z", "empty_cache")
IMPLS = {
    "orig": {},
    "lean": dict(lean=True),
    "lean_rank": dict(lean=True, rank=True),
    "lean_num": dict(lean=True, rank=True, num=True),
    "lean_stride": dict(lean=True, rank=True, num=True, stride=4),
}
VERSIONS = {
    "orig": ("exact", "Cfog.locate with the section timer (baseline)"),
    "lean": ("exact", "shared crop/canvas/allow, no empty_cache, fused peaks + z without compaction or syncs"),
    "lean_rank": ("exact", "lean + 9 -> 7 (CFOG) and 8 -> 6 (structural) channel basis"),
    "lean_num": ("exact", "lean_rank + pruned query/mask FFTs + multi-channel one-pass numerator and local sums"),
    "lean_stride": ("changes", "lean_num + variance on a stride-s grid by spectral folding, interpolated"),
}


class _Sec:
    def __init__(self, owner, name):
        self.o, self.name = owner, name

    def __enter__(self):
        if self.o.profile and self.o.cuda:
            torch.cuda.synchronize()
        self.t = time.perf_counter()

    def __exit__(self, *a):
        if self.o.profile and self.o.cuda:
            torch.cuda.synchronize()
        self.o.timings[self.name] += time.perf_counter() - self.t


def _smooth_sizes(lo, mult, kind):
    out = []
    primes = {"pow2": (2,), "23": (2, 3), "235": (2, 3, 5)}[kind]
    hi = max(2 * lo, 64)
    def rec(v, i):
        if v >= lo and v % mult == 0:
            out.append(v)
        if v >= hi:
            return
        for j in range(i, len(primes)):
            rec(v * primes[j], j)
    rec(1, 0)
    return min(out)


def cfog_basis(dev):
    """U (7, 9) orthonormal rows: the DFT basis over the 9 direction bins without the k = 3 harmonic, which the circular [1, 1, 1] / 3 smoothing removes."""
    c = np.arange(9)
    rows = [np.ones(9) / 3]
    for k in (1, 2, 4):
        rows += [np.cos(2 * np.pi * k * c / 9) * math.sqrt(2 / 9), np.sin(2 * np.pi * k * c / 9) * math.sqrt(2 / 9)]
    return torch.tensor(np.stack(rows), dtype=torch.float32, device=dev)


def struct_basis(sd):
    """E (8, 6) orthonormal columns spanning D B^T: B = the 6 harmonics (k = 0, 1, 2, 4) a half-wave-rectified cosine over 8 bins can have, D the per-channel
    standardisation (1 / (sigma_b + 1e-6)) of the map crop. -> (E, M = E^T D) float64 numpy."""
    b = np.arange(8)
    cols = [np.ones(8) / math.sqrt(8)]
    for k in (1, 2):
        cols += [np.cos(2 * np.pi * k * b / 8) * math.sqrt(2 / 8), np.sin(2 * np.pi * k * b / 8) * math.sqrt(2 / 8)]
    cols += [(-1.0) ** b / math.sqrt(8)]
    Bt = np.stack(cols, 1)                       # 8 x 6
    D = np.diag(1.0 / (np.asarray(sd, np.float64) + 1e-6))
    E, _ = np.linalg.qr(D @ Bt)
    return E, E.T @ D


def _fold(X, s, sig):
    """Spectral folding. X (s, s // 2 + 1) complex half-spectrum of an s x s real array -> (m, m // 2 + 1), m = s / sig: the sum of the sig^2 aliases, so that
    irfft2(result, s=(m, m)) / sig^2 equals the circular result sampled at every sig-th row and column."""
    m = s // sig
    mh = m // 2 + 1
    dev = X.device
    v = torch.arange(mh, device=dev)
    rows = torch.arange(s, device=dev)
    mrows = (-rows) % s
    G = torch.zeros((m, mh), dtype=X.dtype, device=dev)
    for b in range(sig):
        k2 = v + b * m
        direct = (k2 <= s // 2)[None, :]
        Xd = X[:, k2.clamp(max=s // 2)]
        Xm = X[mrows][:, (s - k2).clamp(min=0, max=s // 2)].conj()
        G += torch.where(direct, Xd, Xm).view(sig, m, mh).sum(0)
    return G


def _interp(small, Ho, Wo, sig):
    """Bilinear: small (m, m) sampled at multiples of sig -> (Ho, Wo) at every cell."""
    m = small.shape[0]

    def wts(N):
        i = torch.arange(N, device=small.device)
        i0 = torch.div(i, sig, rounding_mode="floor")
        return i0, (i0 + 1).clamp(max=m - 1), ((i - i0 * sig).float() / sig)
    r0, r1, wr = wts(Ho)
    c0, c1, wc = wts(Wo)
    A = small[r0] * (1 - wr)[:, None] + small[r1] * wr[:, None]
    return A[:, c0] * (1 - wc)[None, :] + A[:, c1] * wc[None, :]


class CfogLean:
    def __init__(self, dev, fused=True, impl="lean_num", profile=False, **opts):
        assert impl in IMPLS, f"impl must be one of {list(IMPLS)}"
        self.dev, self.impl, self.profile = dev, impl, bool(profile)
        self.cf = CF.Cfog(dev, fused=fused)
        self.fused = self.cf.fused
        self.o = dict(lean=False, rank=False, num=False, stride=0, chunk=4, pow2_fft=None, empty_cache=False, share=True, fast_post=True, ncc="full")
        self.o.update(IMPLS[impl])
        self.o.update({k: v for k, v in opts.items() if k != 'keep_ncc'})
        self.cuda = torch.device(dev).type == "cuda"
        self.timings = defaultdict(float)
        self.info = []
        self.calls = 0
        self.keep_ncc = bool(opts.get('keep_ncc', False))
        self.ncc_maps = {}
        self.inputs = {}

    def _sec(self, name):
        return _Sec(self, name)

    # ------------------------------------------------------------------ locate

    def locate(self, f, scene, folder, px, py, err_cfg=None, dyaw=0.0, dscale=1.0):
        self.timings = defaultdict(float)
        self.info = []
        self.ncc_maps = {}
        self.inputs = {}
        self._cache = {}
        with self._sec("load_frame"):
            img = load_frame(f["path"], f["cam"])
        with self._sec("north"):
            north = scene.north_az(float(f["lat"]), float(f["lon"]))
        if self.profile and self.cuda:
            torch.cuda.reset_peak_memory_stats()
        out = {}
        fine, coarse = CF.band_of(f["gsd"])
        for name, gsd, feat in (("cfog_fine", fine, CF.cfog), ("cfog_coarse", coarse, CF.cfog), ("struct", fine, CF.structural)):
            one = self._one_lean if self.o["lean"] else self._one_orig
            out[name] = one(f, img, north, folder, gsd, px, py, err_cfg or {}, feat, dyaw, dscale)
            if (self.o["lean"] and self.o["empty_cache"] or not self.o["lean"]) and self.dev == "cuda":
                with self._sec("empty_cache"):
                    torch.cuda.empty_cache()
        self._cache = {}
        self.calls += 1
        self.timings["_first_call"] = float(self.calls == 1)
        if self.profile and self.cuda:
            self.timings["_peak_alloc_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
        return out

    # ------------------------------------------------------------------ orig, sectioned

    def _one_orig(self, f, img, north, folder, gsd, px, py, err_cfg, feat, dyaw, dscale):
        dev = self.dev
        with self._sec("canvas"):
            canvas, mask = canvas_of(f, img, north, gsd, CF.CELL, err_cfg, dyaw, dscale)
            mask = cv2.erode((mask > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        hq, wq = canvas.shape
        half = CF.PRIOR_M + hq * gsd / 2
        n = int(math.ceil(2 * half / gsd))
        with self._sec("crop_read"):
            crop, wx0, wy0 = CF.Cfog.crop(folder, gsd, px - half, py + half, n)
            crop_t, canvas_t, mask_t = torch.from_numpy(crop).to(dev), torch.from_numpy(canvas).to(dev), torch.from_numpy(mask).to(dev)
        fused = self.fused and feat in CF.FUSED
        if fused:
            with self._sec("features"):
                fm, sq = CF.FUSED[feat](crop_t, True)
                q = CF.FUSED[feat](canvas_t, False)[0]
            if self.keep_ncc:
                self.inputs[(gsd, feat.__name__)] = (fm, q, mask_t)
            with self._sec("map_fft"):
                Fm, Fsq, shape = CF.map_fft(fm, sq)
                del fm, sq
            with self._sec("ncc"):
                ncc = CF.masked_ncc_fused(Fm, Fsq, shape, q, mask_t, n, n)
        else:
            with self._sec("features"):
                fm = feat(crop_t)
                q = feat(canvas_t)
            if self.keep_ncc:
                self.inputs[(gsd, feat.__name__)] = (fm, q, mask_t)
            with self._sec("map_fft"):
                Fm, Fsq, shape = CF.map_fft(fm)
                del fm
            with self._sec("ncc"):
                ncc = CF.masked_ncc(Fm, Fsq, shape, q, mask_t, n, n)
        self.info.append(dict(gsd=gsd, n=n, fft=tuple(shape), channels=len(Fm), query=(hq, wq)))
        del Fm, Fsq
        if self.keep_ncc:
            self.ncc_maps[(gsd, feat.__name__)] = ncc.clone()
        with self._sec("allow"):
            xs = wx0 + (wq / 2 + torch.arange(ncc.shape[1], device=dev)) * gsd
            ys = wy0 - (hq / 2 + torch.arange(ncc.shape[0], device=dev)) * gsd
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            allow = torch.hypot(xx - px, yy - py) <= CF.PRIOR_M
            enough = int(allow.sum()) >= 2
        if not enough:
            return [], -1e9
        with self._sec("peaks"):
            ix, iy, v = CF.peaks(ncc, allow, max(1, int(CF.HIT_M / gsd)), CF.N_OUT)
        with self._sec("z"):
            z = float((v[0] - ncc[allow].mean()) / ncc[allow].std().clamp(min=1e-9))
            spots = [(float(xx[b, a]), float(yy[b, a])) for a, b in zip(ix.tolist(), iy.tolist())]
        return spots, z

    # ------------------------------------------------------------------ lean

    def _prep(self, f, img, north, folder, gsd, px, py, err_cfg, dyaw, dscale):
        c = self._cache.get(gsd) if self.o["share"] else None
        if c is not None:
            return c
        dev = self.dev
        with self._sec("canvas"):
            canvas, mask = canvas_of(f, img, north, gsd, CF.CELL, err_cfg, dyaw, dscale)
            mask = cv2.erode((mask > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        hq, wq = canvas.shape
        half = CF.PRIOR_M + hq * gsd / 2
        n = int(math.ceil(2 * half / gsd))
        with self._sec("crop_read"):
            crop, wx0, wy0 = CF.Cfog.crop(folder, gsd, px - half, py + half, n)
            c = dict(crop=torch.from_numpy(crop).to(dev), canvas=torch.from_numpy(canvas).to(dev), mask=torch.from_numpy(mask).to(dev),
                     hq=hq, wq=wq, n=n, wx0=wx0, wy0=wy0, allow=None)
        self._cache[gsd] = c
        return c

    def _allow(self, c, gsd, px, py):
        if c["allow"] is None:
            with self._sec("allow"):
                dev, n, hq, wq = self.dev, c["n"], c["hq"], c["wq"]
                Ho, Wo = n - hq + 1, n - wq + 1
                xs = c["wx0"] + (wq / 2 + torch.arange(Wo, device=dev)) * gsd           # the expressions of Cfog.one, on 1-D vectors
                ys = c["wy0"] - (hq / 2 + torch.arange(Ho, device=dev)) * gsd
                allow = torch.hypot((xs - px)[None, :], (ys - py)[:, None]) <= CF.PRIOR_M
                c["allow"] = (allow, xs.cpu().numpy(), ys.cpu().numpy())
        return c["allow"]

    def _fft_size(self, n):
        kind = self.o["pow2_fft"]
        mult = 2 * self.o["stride"] if self.o["stride"] else 1
        if kind is None and mult == 1:
            return cv2.getOptimalDFTSize(n)
        return _smooth_sizes(n, mult, kind or "235")

    def _one_lean(self, f, img, north, folder, gsd, px, py, err_cfg, feat, dyaw, dscale):
        dev, o = self.dev, self.o
        c = self._prep(f, img, north, folder, gsd, px, py, err_cfg, dyaw, dscale)
        n, hq, wq, mask = c["n"], c["hq"], c["wq"], c["mask"]
        fused = self.fused and feat in CF.FUSED
        is_struct = feat is CF.structural
        with self._sec("features"):
            Eproj = None
            if fused and o["rank"] and is_struct:
                fm, sq, Eproj = self._struct_map_rank(c["crop"])
                q = CF.FUSED[feat](c["canvas"], False)[0]
            elif fused:
                fm, sq = CF.FUSED[feat](c["crop"], True)
                q = CF.FUSED[feat](c["canvas"], False)[0]
            else:
                fm, sq, q = feat(c["crop"]), None, feat(c["canvas"])
            nm = mask.sum()
            qz = (q - (q * mask).sum((1, 2), keepdim=True) / nm) * mask
            qsum = float((qz ** 2).sum())
            nf = float(nm)
            if sq is None:
                sq = torch.zeros(fm.shape[1:], dtype=fm.dtype, device=dev)
                for k in range(len(fm)):
                    sq += fm[k] ** 2
        if o["rank"]:
            with self._sec("rank_proj"):
                fm, qz, sq = self._project(fm, qz, sq, is_struct, Eproj)
        s = self._fft_size(n)
        info = dict(gsd=gsd, n=n, fft=(s, s), channels=len(fm), query=(hq, wq))
        self.info.append(info)
        ncc = self._ncc(fm, sq, qz, mask, qsum, nf, n, s, is_struct)
        del fm, sq
        if self.keep_ncc:
            self.ncc_maps[(gsd, feat.__name__)] = ncc.clone()
        allow, xs, ys = self._allow(c, gsd, px, py)
        if not o["fast_post"]:
            with self._sec("peaks"):
                ix, iy, v = CF.peaks(ncc, allow, max(1, int(CF.HIT_M / gsd)), CF.N_OUT)
            with self._sec("z"):
                if int(allow.sum()) < 2:
                    return [], -1e9
                z = float((v[0] - ncc[allow].mean()) / ncc[allow].std().clamp(min=1e-9))
                return [(float(xs[a]), float(ys[b])) for a, b in zip(ix.tolist(), iy.tolist())], z
        return self._post(ncc, allow, xs, ys, max(1, int(CF.HIT_M / gsd)))

    # features -> the exact low-dimensional channel basis
    def _struct_map_rank(self, crop):
        """structural_fused's map side straight into the 6-dim basis: the raw channels, their mean / std (as structural_fused takes them), then
        g = E^T D (x - mu) as one matrix product, so the 8 standardised channels are never written. -> (g (6, H, W), sq = sum g^2, E (8, 6))."""
        dev = crop.device
        Kc = cuda_ops.ops(dev)
        g8 = crop.float().contiguous()
        raw = torch.empty((CF.STRUCT_BINS,) + tuple(g8.shape), device=dev)
        Kc.structural(g8, raw, CF._prm("struct", dev))
        mu = torch.stack([raw[b].mean() for b in range(CF.STRUCT_BINS)])
        sd = torch.stack([raw[b].std(unbiased=False) for b in range(CF.STRUCT_BINS)])
        E, M = struct_basis(sd.double().cpu().numpy())
        Mt = torch.tensor(M, dtype=torch.float32, device=dev)
        H, W = g8.shape
        g = torch.mm(Mt, raw.view(8, -1))
        del raw
        g -= torch.mv(Mt, mu)[:, None]
        g = g.view(6, H, W)
        sq = torch.zeros((H, W), device=dev)
        for k in range(6):
            sq += g[k] ** 2
        return g, sq, torch.tensor(E, dtype=torch.float32, device=dev)

    def _project(self, fm, qz, sq, is_struct, E):
        dev = fm.device
        C, H, W = fm.shape
        if E is not None:                      # structural, already projected on the map side
            return fm, torch.mm(E.T, qz.reshape(8, -1)).view(6, *qz.shape[1:]), sq
        if not is_struct:
            U = cfog_basis(dev)
            g = torch.mm(U, fm.view(C, -1)).view(7, H, W)
            if self.o.get("sq_from_proj", True):         # the same channels feed S(sq) and the S(m_k)^2 terms, so their rounding cancels together
                sq = torch.zeros((H, W), dtype=g.dtype, device=dev)
                for k in range(7):
                    sq += g[k] ** 2
            return g, torch.mm(U, qz.reshape(C, -1)).view(7, *qz.shape[1:]), sq
        # structural without the fused kernels: the 6 dominant directions of the channels' Gram matrix (float64 sums; 8 x 8 eigenproblem)
        Gm = torch.empty((C, C), dtype=torch.float64)
        for i in range(C):
            for j in range(i, C):
                Gm[i, j] = Gm[j, i] = (fm[i] * fm[j]).sum(dtype=torch.float64)
        V = np.linalg.eigh(Gm.numpy())[1][:, -6:]
        E = torch.tensor(V, dtype=torch.float32, device=dev)
        return torch.mm(E.T, fm.view(C, -1)).view(6, H, W), torch.mm(E.T, qz.reshape(C, -1)).view(6, *qz.shape[1:]), sq

    def _use_tiled(self, n, h, w):
        m = self.o["ncc"]
        assert m in ("full", "tiled", "auto"), f"ncc must be full, tiled or auto, not {m!r}"
        if self.o["stride"] or m == "full":
            return False
        return m == "tiled" or (n >= 4096 and max(h, w) <= 160)

    # masked NCC with the lean variants
    def _ncc(self, fm, sq, qz, mask, qsum, nf, n, s, is_struct):
        dev, o = fm.device, self.o
        K = cuda_ops.ops(dev) if self.fused else None
        KL = VL.ops(dev) if K is not None else None
        C = len(fm)
        h, w = mask.shape
        Ho, Wo = n - h + 1, n - w + 1
        half = s // 2 + 1
        if self._use_tiled(n, h, w):
            with self._sec("ncc"):
                from coarse.rankers import cfog_ncc_v2 as NV2
                out = NV2.masked_ncc_v2(fm, sq, qz, mask, Ho, Wo, impl="tiled")   # qz is already centred and masked: the re-centring inside is a no-op
                qp = float((qz ** 2).sum())
                if qp != qsum:      # rank projection: the denominator uses the unprojected query energy (qsum), the tiled path saw the projected one
                    out = out * math.sqrt(qp / qsum)
                return out
        with self._sec("map_fft"):
            Fm = torch.empty((C, s, half), dtype=torch.complex64, device=dev)
            for k in range(C):
                Fm[k] = torch.fft.rfft2(fm[k], s=(s, s))
            Fsq = torch.fft.rfft2(sq, s=(s, s)).contiguous()
        with self._sec("ncc"):
            if o["num"]:
                pr = lambda x: torch.fft.fft(torch.fft.rfft(x, n=s, dim=-1), n=s, dim=-2).contiguous()     # rows beyond h are zero: skipped in the 1-D row pass
            else:
                pr = lambda x: torch.fft.rfft2(x, s=(s, s)).contiguous()
            Fmask = pr(mask)
            acc = torch.zeros((s, half), dtype=torch.complex64, device=dev)
            g = max(1, int(o["chunk"])) if o["num"] else 1
            for c0 in range(0, C, g):
                Q = torch.stack([pr(qz[k]) for k in range(c0, min(c0 + g, C))])
                if KL is not None and o["num"]:
                    KL.cmul_sum(acc, Fm[c0:c0 + len(Q)], Q, accumulate=c0 > 0)
                elif K is not None:
                    for j in range(len(Q)):
                        K.cmul_conj(acc, Fm[c0 + j], Q[j], accumulate=True)
                else:
                    for j in range(len(Q)):
                        acc += Fm[c0 + j] * torch.conj(Q[j])
                del Q
            num = torch.fft.irfft2(acc, s=(s, s)).contiguous()
            if o["stride"]:
                var = self._var_stride(Fm, Fsq, Fmask, nf, s, Ho, Wo, is_struct, acc, num, qsum)
                return var
            P = acc
            if K is not None:
                K.cmul_conj(P, Fsq, Fmask)
            else:
                P = Fsq * torch.conj(Fmask)
            var = torch.fft.irfft2(P, s=(s, s)).contiguous()
            if KL is not None and o["num"]:
                for c0 in range(0, C, g):
                    cc = min(g, C - c0)
                    Pb = torch.empty((cc, s, half), dtype=torch.complex64, device=dev)
                    KL.prod_w(Pb, Fm[c0:c0 + cc], Fmask)
                    t = torch.fft.irfft2(Pb, s=(s, s)).contiguous()
                    del Pb
                    KL.sqsub(var.view(-1), t.view(cc, -1), nf)
                    del t
            else:
                for k in range(C):
                    if K is not None:
                        K.cmul_conj(P, Fm[k], Fmask)
                        K.sub_sq_div(var, torch.fft.irfft2(P, s=(s, s)).contiguous(), nf)
                    else:
                        var -= torch.fft.irfft2(Fm[k] * torch.conj(Fmask), s=(s, s)) ** 2 / nf
            if K is not None:
                out = torch.empty((Ho, Wo), device=dev)
                K.ncc_finish(out, num, var, qsum)
            else:
                out = (num / torch.sqrt(var.clamp_min(1e-6) * qsum))[:Ho, :Wo]
        return out

    def _var_stride(self, Fm, Fsq, Fmask, nf, s, Ho, Wo, is_struct, acc, num, qsum):
        sig = self.o["stride"]
        m = s // sig
        C = len(Fm)
        W = torch.conj(Fmask)
        L = torch.stack([_fold(Fm[k] * W, s, sig) for k in range(C)])
        Ls = torch.fft.irfft2(L, s=(m, m)) / sig ** 2
        del L
        t = torch.zeros((m, m), device=Fm.device)
        for k in range(C):
            t = t - Ls[k] ** 2 / nf
        if is_struct:
            S2 = torch.fft.irfft2(Fsq * W, s=(s, s))[:Ho, :Wo]
            var = S2 + _interp(t, Ho, Wo, sig)
        else:
            S2s = torch.fft.irfft2(_fold(Fsq * W, s, sig), s=(m, m)) / sig ** 2
            var = _interp(S2s + t, Ho, Wo, sig)
        return num[:Ho, :Wo] / torch.sqrt(var.clamp_min(1e-6) * qsum)

    # ------------------------------------------------------------------ peaks + z without compaction

    def _post(self, ncc, allow, xs, ys, nms):
        dev = ncc.device
        H, W = ncc.shape
        NEG = -1e9
        with self._sec("z"):
            Z = torch.where(allow, ncc, torch.zeros((), device=dev))
            st = torch.stack([allow.sum(dtype=torch.float64), Z.sum(dtype=torch.float64), (Z * Z).sum(dtype=torch.float64)])
            Z.masked_fill_(~allow, NEG)
        with self._sec("peaks"):
            b = nms + 1
            bm, bi = F.max_pool2d(Z[None, None], b, b, ceil_mode=True, return_indices=True)
            bm, bi = bm[0, 0], bi[0, 0]
            st_h = st.cpu().numpy()                 # the one synchronisation point
            bmn, bin_ = bm.cpu().numpy(), bi.cpu().numpy()
            cnt, S, SS = st_h
            if cnt < 2:
                return [], -1e9
            by, bx = bin_ // W, bin_ % W
            gh, gw = bmn.shape
            P = lambda a, fill: np.pad(a, 1, constant_values=fill)
            bmP, byP, bxP = P(bmn, -np.inf), P(by, -10 ** 9), P(bx, -10 ** 9)
            reject = np.zeros(bmn.shape, bool)
            undec = np.zeros(bmn.shape, bool)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    sl = (slice(1 + di, 1 + di + gh), slice(1 + dj, 1 + dj + gw))
                    gt = bmP[sl] > bmn
                    inw = (np.abs(byP[sl] - by) <= nms) & (np.abs(bxP[sl] - bx) <= nms)
                    reject |= gt & inw
                    undec |= gt & ~inw
            keep = (bmn > -1e8) & ~reject
            und = np.argwhere(keep & undec)
            if len(und):
                ar = torch.arange(-nms, nms + 1, device=dev)
                for i0 in range(0, len(und), 64):
                    u = und[i0:i0 + 64]
                    cy = torch.from_numpy(by[u[:, 0], u[:, 1]]).to(dev)
                    cx = torch.from_numpy(bx[u[:, 0], u[:, 1]]).to(dev)
                    r = cy[:, None] + ar[None, :]
                    cc = cx[:, None] + ar[None, :]
                    vr, vc = (r >= 0) & (r < H), (cc >= 0) & (cc < W)
                    win = Z[r.clamp(0, H - 1)[:, :, None], cc.clamp(0, W - 1)[:, None, :]]
                    win = win.masked_fill(~(vr[:, :, None] & vc[:, None, :]), -float("inf"))
                    wm = win.amax((1, 2)).cpu().numpy()
                    for (bi_, bj_), m_ in zip(u, wm):
                        if m_ > bmn[bi_, bj_]:
                            keep[bi_, bj_] = False
            sel = np.argwhere(keep)
            vals = bmn[sel[:, 0], sel[:, 1]]
            flat = by[sel[:, 0], sel[:, 1]].astype(np.int64) * W + bx[sel[:, 0], sel[:, 1]]
            order = np.lexsort((flat, -vals))[:CF.N_OUT]
            vals, flat = vals[order], flat[order]
            spots = [(float(xs[i % W]), float(ys[i // W])) for i in flat]
        mean = S / cnt
        std = max(math.sqrt(max(SS - S * S / cnt, 0.0) / (cnt - 1)), 1e-9)
        return spots, float((vals[0] - mean) / std) if len(vals) else -1e9
