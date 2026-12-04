"""Faster versions of the CFOG / structural masked NCC (cfog.py masked_ncc), taking the map FEATURES so each version picks its own transforms.

masked_ncc_v2(fm, sq, q, mask, n_out_h, n_out_w, impl=..., allow=None, **opts) -> (n_out_h, n_out_w) NCC map, where output (i, j) is the NCC with the
query's top-left corner at map pixel (i, j), as masked_ncc's. fm (C, H, W) features, sq (H, W) = sum over channels of fm ** 2 (or None: computed),
q (C, h, w) query features, mask (h, w) float footprint mask. n_out_h / n_out_w: output size (None = H - h + 1 / W - w + 1; at most that).

allow (bool (n_out_h, n_out_w), optional): the tiled versions skip tiles whose valid outputs are all outside `allow`; those outputs are -inf
(NOT the NCC). Positions inside `allow` are always computed. Tiles whose features are entirely zero (off the map) are not transformed either; their
outputs are 0.0 (masked_ncc gives 0 + FFT rounding noise there: num and var are exactly 0 in exact arithmetic and the denominator is clamped).
"full" ignores allow and computes everything.

Versions (VERSIONS): "full" the current algorithm; "tiled" overlap-save, exact; "tiled_mixed" numerator path in fp16, changes results;
"tiled_graph" tiled with the tile loop in a CUDA graph, exact. The tiled versions use the custom kernels (cuda_ops/v2_cfogncc.cu) when ops(dev) can
build them (opts use_kernels=True) and otherwise the pure-torch implementation of the same math, which is also the oracle the kernels are tested against.
"""
import math
from itertools import product

import torch
import torch.nn.functional as F

from coarse.rankers import cfog as CF
from cuda_ops import v2_cfogncc as V2

VERSIONS = {
    "full": ("exact", "current algorithm: full-crop FFTs (map_fft + masked_ncc, or masked_ncc_fused with fused=True)"),
    "tiled": ("exact", "overlap-save tiles of T x T; 9 query FFTs once; per tile batched rfft2, one fused product kernel, batched irfft2, one finish kernel"),
    "tiled_mixed": ("changes", "tiled with the numerator path (map and query FFTs, product, inverse) in fp16; variance path stays float32"),
    "tiled_graph": ("exact", "tiled with the per-batch kernel/FFT sequence captured in a CUDA graph (GPU only, falls back to tiled)"),
}
TILES = (512, 1024, 2048)
ZERO_BLOCK = 64         # granularity of the off-map (all-zero) tile test


def choose_tile(h, w, tiles=TILES):
    """Smallest tile in `tiles` with T >= 2 * max(h, w); a bigger power of 2 if none."""
    m = 2 * max(h, w)
    for T in tiles:
        if T >= m:
            return T
    return 1 << (m - 1).bit_length()


def _geometry(h, w, T):
    Bh, Bw = T - h + 1, T - w + 1
    assert Bh >= 1 and Bw >= 1, f"tile {T} too small for a {h} x {w} query"
    return Bh, Bw


def _origins(Ho, Wo, Bh, Bw):
    return [(r, c) for r in range(0, Ho, Bh) for c in range(0, Wo, Bw)]


def plan(n, h, w, T=None, C=9, circle=True, bytes_per_pass=2, l2_bytes=4 * 2 ** 20):
    """Counts and rough costs of every version for an n x n map crop and an h x w query (2 m: n ~ 5100-5300, h, w ~ 60-400 px; 4 m: n ~ 2600).
    Returns a dict: tile geometry, tile counts (total, kept inside the search circle, i.e. computed), FFT sizes, and per version an estimate of the
    FFT count, FLOPs, bytes moved (global memory) and the peak working set in bytes. Estimates: a real FFT of N points = 2.5 N log2 N flops; a
    cuFFT of more than L2 size reads and writes its data `bytes_per_pass` (2) times; each element-wise pass reads and writes once.
    A tile FFT whose real plane is at most l2_bytes / 4 (the 4 MB L2 of the Orin NX) is assumed to make one pass instead of bytes_per_pass.
    circle: the allowed outputs are the disc inscribed in the output grid (what Cfog.one's PRIOR_M circle is, up to the photo size)."""
    T = T or choose_tile(h, w)
    Bh, Bw = _geometry(h, w, T)
    Ho, Wo = n - h + 1, n - w + 1
    org = _origins(Ho, Wo, Bh, Bw)
    cy, cx, rad = Ho / 2, Wo / 2, min(Ho, Wo) / 2
    def hit(r, c):          # does the tile's output rectangle touch the disc
        y = min(max(cy, r), min(r + Bh, Ho)); x = min(max(cx, c), min(c + Bw, Wo))
        return (y - cy) ** 2 + (x - cx) ** 2 <= rad ** 2
    kept = [o for o in org if (not circle) or hit(*o)]
    S = (cv2_size(n), cv2_size(n))
    fft = lambda N: 2.5 * N * math.log2(max(N, 2))
    fb = lambda N: bytes_per_pass * 8 * N        # real <-> half-size complex: 4N bytes real + 4N bytes complex per pass
    N = S[0] * S[1]
    E = S[0] * (S[1] // 2 + 1)
    cb = 8  # bytes of a complex64
    out = dict(n=n, h=h, w=w, T=T, B=(Bh, Bw), full_fft=S, outputs=(Ho, Wo), tiles=len(org), kept=len(kept), kept_frac=len(kept) / len(org))
    # full: C+1 map rfft2, 1 mask, C query (padded to the crop), 1 numerator irfft, 1 var irfft, C local-sum irffts; fused element-wise kernels
    nfull = (C + 1) + 1 + C + 2 + C
    out["full"] = dict(ffts=nfull, fft_size=S,
                       flops=nfull * fft(N) + (C + 1 + C + 1) * 8 * E + 3 * N * C,
                       bytes=nfull * fb(N) + (C * 3 + 1 + C * 3 + 1) * E * cb + (C + 1) * N * 4,    # products (read 2 write 1 each) + sub_sq_div + finish
                       peak=(C + 1) * E * cb + 3 * E * cb + (C + 2) * N * 4)
    TT, Et = T * T, T * (T // 2 + 1)
    tp = 1 if TT * 4 <= l2_bytes // 4 else bytes_per_pass
    fb = lambda N, _p=tp: _p * 8 * N              # from here on: tile FFTs
    nt = len(kept)
    qf = (C + 1) * fft(TT)           # query + mask rfft2 at T once
    qb = (C + 1) * fb(TT)
    out["tile_passes"] = tp
    per_flops = (C + 1) * fft(TT) + (C + 2) * fft(TT) + (C * 8 + 6 * (C + 1) + 4 * C) * Et
    per_bytes = ((C + 1) * TT * 4 * 2                         # gather: read the tile, write it
                 + (C + 1) * fb(TT) + (C + 2) * fb(TT)         # batched FFTs
                 + ((C + 1) + 2 * C * 0 + (C + 2)) * Et * cb + C * Et * cb + Et * cb       # product kernel: read tile spectra, Fq, Fk; write (C+2) planes
                 + (C + 2) * TT * 4 + Bh * Bw * 4)             # finish: read the planes, write the outputs
    out["tiled"] = dict(ffts=nt * (2 * C + 3) + C + 1, fft_size=(T, T), flops=qf + nt * per_flops, bytes=qb + nt * per_bytes,
                        peak_per_tile=((C + 1) * TT * 4 + (C + 1) * Et * cb + (C + 2) * Et * cb + (C + 2) * TT * 4))
    # mixed: + a half-precision C-channel forward FFT, product and inverse; the fp32 C+1 forward and C+1 inverse planes remain (variance needs them)
    hf = lambda N: 2.5 * N * math.log2(N)
    mixed_extra_flops = C * hf(TT) + hf(TT) + 8 * C * Et
    mixed_extra_bytes = C * TT * 2 * 2 + C * fb(TT) / 2 + C * Et * 4 + Et * 4 * 2 + fb(TT) / 2 - (Et * cb * 2 + TT * 4)   # half data = half the bytes
    out["tiled_mixed"] = dict(ffts=nt * (2 * C + 3 + C + 1) + C + 1, fft_size=(T, T), flops=out["tiled"]["flops"] + nt * (mixed_extra_flops - fft(TT) - 8 * Et),
                              bytes=out["tiled"]["bytes"] + nt * mixed_extra_bytes,
                              peak_per_tile=out["tiled"]["peak_per_tile"] + C * TT * 2 + C * Et * 4)
    out["tiled_graph"] = dict(out["tiled"])
    for k in ("full", "tiled", "tiled_mixed", "tiled_graph"):
        out[k]["ms_at_flops_bw"] = {"bw_ms@102GB/s": 1e3 * out[k]["bytes"] / 102.4e9, "fp32_ms@0.63TF": 1e3 * out[k]["flops"] / 0.63e12}
    return out


def best_tile(n, h, w, C=9, tiles=(256, 512, 1024, 2048), **kw):
    """The tile in `tiles` (>= max(h, w) + 1) with the smallest estimated bytes moved (plan()); the default rule (choose_tile) only looks at the query."""
    ok = [T for T in tiles if T > max(h, w)] or [choose_tile(h, w)]
    return min(ok, key=lambda T: plan(n, h, w, T, C, **kw)["tiled"]["bytes"])


def cv2_size(n):
    import cv2
    return cv2.getOptimalDFTSize(n)


# ---------------------------------------------------------------- full

def _full(fm, sq, q, mask, Ho, Wo, fused=False, **_):
    h, w = mask.shape
    H0, W0 = Ho + h - 1, Wo + w - 1
    f = fm[:, :H0, :W0]
    Fm, Fsq, shape = CF.map_fft(f, None if sq is None else sq[:H0, :W0])
    fn = CF.masked_ncc_fused if fused and V2_cuda_ops(fm.device) else CF.masked_ncc
    return fn(Fm, Fsq, shape, q, mask, H0, W0)


def V2_cuda_ops(dev):
    import cuda_ops
    return cuda_ops.ops(dev) is not None


# ---------------------------------------------------------------- tiled

def _pow2(T):
    return T > 0 and T & (T - 1) == 0


def _tile_lists(sq, allow, org, T, Bh, Bw, Ho, Wo, skip_zero=True):
    """-> (kept, zero, skipped) lists of tile origins. skipped: no valid output inside allow. zero: all features zero (nothing to transform)."""
    keep = [True] * len(org)
    if allow is not None:
        a = F.max_pool2d(allow.float()[None, None], (Bh, Bw), (Bh, Bw), ceil_mode=True)[0, 0].cpu()
        keep = [bool(a[r // Bh, c // Bw]) for r, c in org]
    zero = [False] * len(org)
    if skip_zero:
        H, W = sq.shape
        g = ZERO_BLOCK
        occ = F.max_pool2d((sq > 0).float()[None, None], g, g, ceil_mode=True)[0, 0].cpu()
        for i, (r, c) in enumerate(org):
            if not keep[i] or r >= H or c >= W:
                continue
            r1, c1 = min(r + T, H), min(c + T, W)
            zero[i] = not bool(occ[r // g:(r1 - 1) // g + 1, c // g:(c1 - 1) // g + 1].any())
    return ([o for o, k, z in zip(org, keep, zero) if k and not z], [o for o, k, z in zip(org, keep, zero) if k and z],
            [o for o, k in zip(org, keep) if not k])


def _auto_batch(T, C, max_mb):
    Et = T * (T // 2 + 1)
    per = (C + 1) * T * T * 4 + (C + 1) * Et * 8 + (C + 2) * Et * 8 + (C + 2) * T * T * 4
    return int(max(1, min(16, max_mb * 2 ** 20 // per))), per


def _gather_ref(fm, sq, org, T):
    C, H, W = fm.shape
    out = torch.zeros((len(org), C + 1, T, T), dtype=torch.float32, device=fm.device)
    for b, (r, c) in enumerate(org):
        rr, cc = min(T, H - r), min(T, W - c)
        out[b, :C, :rr, :cc] = fm[:, r:r + rr, c:c + cc]
        out[b, C, :rr, :cc] = sq[r:r + rr, c:c + cc]
    return out


def _gather_h_ref(fm, mu, sm, org, T):
    C, H, W = fm.shape
    out = torch.zeros((len(org), C, T, T), dtype=torch.float32, device=fm.device)
    for b, (r, c) in enumerate(org):
        rr, cc = min(T, H - r), min(T, W - c)
        out[b, :, :rr, :cc] = (fm[:, r:r + rr, c:c + cc] - mu[:, None, None]) * sm
    return out.half()


def _prod_ref(Ft, Fq, Fk):
    """Same products and channel order as the kernel. Ft (nb, C+1, T, Tf) -> (nb, C+2, T, Tf)."""
    nb, C1 = Ft.shape[:2]
    C = C1 - 1
    out = torch.empty((nb, C + 2) + Ft.shape[2:], dtype=torch.complex64, device=Ft.device)
    acc = torch.zeros_like(Ft[:, 0])
    kc = torch.conj(Fk)
    for c in range(C):
        acc += Ft[:, c] * torch.conj(Fq[c])
        out[:, 2 + c] = Ft[:, c] * kc
    out[:, 0] = acc
    out[:, 1] = Ft[:, C] * kc
    return out


def _finish_ref(out, num, vb, org, nscale, nf, qsum, Bh, Bw):
    """num (nb, T, T); vb (nb, C + 1, T, T): plane 0 = S(sq), 1 + c = S(m_c)."""
    Ho, Wo = out.shape
    var = vb[:, 0].clone()
    for c in range(vb.shape[1] - 1):
        var -= vb[:, 1 + c] ** 2 / nf
    nv = num * nscale if nscale != 1.0 else num
    res = nv / torch.sqrt(var.clamp_min(1e-6) * qsum)
    for b, (r, c) in enumerate(org):
        bh, bw = min(Bh, Ho - r), min(Bw, Wo - c)
        out[r:r + bh, c:c + bw] = res[b, :bh, :bw]


def _hround(x):
    return x.half().float()


class _Half:
    """The half-precision numerator path: native cuFFT fp16 on CUDA, rounded-to-fp16 emulation (fp32 FFTs) elsewhere."""

    def __init__(self, dev):
        self.native = torch.device(dev).type == "cuda"

    def rfft2(self, x):
        """x half (..., T, T) -> (..., T, Tf, 2) half contiguous (re, im)."""
        if self.native:
            return torch.view_as_real(torch.fft.rfft2(x)).contiguous()
        return torch.view_as_real(torch.fft.rfft2(x.float())).half().contiguous()

    def irfft2(self, A, T):
        """A (nb, T, Tf, 2) half -> (nb, T, T) float32, NOT normalised by 1 / T^2 (norm="forward")."""
        if self.native:
            return torch.fft.irfft2(torch.view_as_complex(A), s=(T, T), norm="forward").float().contiguous()
        return _hround(torch.fft.irfft2(torch.view_as_complex(A.float().contiguous()), s=(T, T), norm="forward"))


def _p2(x):
    return 2.0 ** math.floor(math.log2(x))


def _tiled(fm, sq, q, mask, Ho, Wo, allow=None, T=None, tiles_per_batch=None, max_mb=384, mixed=False, graph=False, use_kernels=True,
           skip_zero=True, check_overflow=True, fill=float("-inf"), stats=None, **_):
    dev = fm.device
    C, H, W = fm.shape
    h, w = mask.shape
    fm = fm.contiguous()
    if sq is None:
        sq = torch.zeros((H, W), dtype=fm.dtype, device=dev)
        for c in range(C):
            sq += fm[c] ** 2
    sq = sq.contiguous()
    T = best_tile(max(Ho + h - 1, Wo + w - 1), h, w, C) if T == "best" else (T or choose_tile(h, w))
    Bh, Bw = _geometry(h, w, T)
    assert Ho <= H - h + 1 and Wo <= W - w + 1, "output larger than the valid correlation range"
    assert not mixed or _pow2(T), "half-precision FFTs need a power-of-2 tile"
    K = V2.ops(dev) if use_kernels else None
    nb, per = _auto_batch(T, C, max_mb)
    nb = tiles_per_batch or nb
    org_all = _origins(Ho, Wo, Bh, Bw)
    kept, zero, skipped = _tile_lists(sq, allow, org_all, T, Bh, Bw, Ho, Wo, skip_zero)
    out = torch.full((Ho, Wo), fill if allow is not None else 0.0, dtype=torch.float32, device=dev)
    for r, c in zero:
        out[r:r + Bh, c:c + Bw] = 0.0
    if stats is not None:
        stats.update(T=T, tiles=len(org_all), kept=len(kept), zero=len(zero), skipped=len(skipped), tiles_per_batch=nb, kernels=K is not None,
                     est_peak_bytes=nb * per, half_fallbacks=0, graph=False)
    if not kept:
        return out
    # query side, once: qz, spectra at T x T
    n = mask.sum()
    qz = (q - (q * mask).sum((1, 2), keepdim=True) / n) * mask
    qsum = float((qz ** 2).sum())
    nf = float(n)
    Fk = torch.fft.rfft2(mask, s=(T, T)).contiguous()                      # not conjugated: the kernels and _prod_ref conjugate it
    Fq = torch.fft.rfft2(qz, s=(T, T)).contiguous()
    org_t = torch.tensor(kept, dtype=torch.int32, device=dev)
    half = None
    if mixed:
        half = _Half(dev)
        mu = fm.mean((1, 2)).contiguous()
        M = float(torch.maximum(fm.amax((1, 2)) - mu, mu - fm.amin((1, 2))).max())
        sm = _p2(2 ** 14 / (T * T * M)) if M > 0 else 1.0
        l1 = float(qz.abs().sum((1, 2)).max())
        sqs = _p2(2 ** 14 / l1) if l1 > 0 else 1.0
        g = 2.0 ** -16
        nscale = 1.0 / (T * T * g * sm * sqs)
        Fqh = half.rfft2(F.pad(qz * sqs, (0, T - w, 0, T - h)).half())
        if stats is not None:
            stats.update(sm=sm, sq_scale=sqs, g=g)

    def chunk_fp32(org_c, orgt_c, o):
        """One batch, the whole computation in float32 -> writes into o."""
        nbc = len(org_c)
        if K is not None:
            tl = torch.empty((nbc, C + 1, T, T), dtype=torch.float32, device=dev)
            K.gather(tl, fm, sq, orgt_c, T)
        else:
            tl = _gather_ref(fm, sq, org_c, T)
        Ft = torch.fft.rfft2(tl).contiguous()
        del tl
        if K is not None:
            buf = torch.empty((nbc, C + 2) + Ft.shape[2:], dtype=torch.complex64, device=dev)
            K.prod(buf, Ft, Fq, Fk)
        else:
            buf = _prod_ref(Ft, Fq, Fk)
        del Ft
        real = torch.fft.irfft2(buf, s=(T, T)).contiguous()
        del buf
        if K is not None:
            K.finish(o, real, (C + 2) * T * T, real.view(-1)[T * T:], (C + 2) * T * T, orgt_c, 1.0, nf, qsum, C, T, Bh, Bw)
        else:
            _finish_ref(o, real[:, 0], real[:, 1:], org_c, 1.0, nf, qsum, Bh, Bw)

    def chunk_mixed(org_c, orgt_c, o):
        nbc = len(org_c)
        if K is not None:
            th = torch.empty((nbc, C, T, T), dtype=torch.float16, device=dev)
            K.gather_h(th, fm, mu, orgt_c, sm, T)
        else:
            th = _gather_h_ref(fm, mu, sm, org_c, T)
        Fh = half.rfft2(th)
        del th
        if K is not None:
            A = torch.empty((nbc,) + Fh.shape[2:], dtype=torch.float16, device=dev)
            K.prod_h(A, Fh, Fqh, g)
        else:
            Fc = torch.view_as_complex(Fh.float().contiguous())
            Qc = torch.view_as_complex(Fqh.float().contiguous())
            acc = torch.zeros_like(Fc[:, 0])
            for c in range(C):
                acc += Fc[:, c] * torch.conj(Qc[c])
            A = _hround(torch.view_as_real(acc * g)).half()
        del Fh
        num = half.irfft2(A, T)
        if check_overflow and not bool(torch.isfinite(num).all()):
            if stats is not None:
                stats["half_fallbacks"] += 1
            return chunk_fp32(org_c, orgt_c, o)
        # variance path, float32
        if K is not None:
            tl = torch.empty((nbc, C + 1, T, T), dtype=torch.float32, device=dev)
            K.gather(tl, fm, sq, orgt_c, T)
        else:
            tl = _gather_ref(fm, sq, org_c, T)
        Ft = torch.fft.rfft2(tl).contiguous()
        del tl
        if K is not None:
            buf = torch.empty_like(Ft)
            K.prod_var(buf, Ft, Fk)
        else:
            kc = torch.conj(Fk)
            buf = torch.empty_like(Ft)
            buf[:, 0] = Ft[:, C] * kc
            for c in range(C):
                buf[:, 1 + c] = Ft[:, c] * kc
        del Ft
        vb = torch.fft.irfft2(buf, s=(T, T)).contiguous()
        del buf
        if K is not None:
            K.finish(o, num, T * T, vb, (C + 1) * T * T, orgt_c, nscale, nf, qsum, C, T, Bh, Bw)
        else:
            _finish_ref(o, num, vb, org_c, nscale, nf, qsum, Bh, Bw)

    run = chunk_mixed if mixed else chunk_fp32
    batches = [(kept[i:i + nb], org_t[i:i + nb]) for i in range(0, len(kept), nb)]
    if graph and K is not None and dev.type == "cuda" and not mixed:
        try:
            _run_graph(chunk_fp32, batches, nb, out, dev)
            if stats is not None:
                stats["graph"] = True
            return out
        except Exception as e:      # capture or replay not possible: redo it eagerly (outputs are overwritten in full)
            if stats is not None:
                stats["graph_error"] = f"{type(e).__name__}: {e}"
    for org_c, orgt_c in batches:
        run(org_c, orgt_c, out)
    return out


def _run_graph(chunk, batches, nb, out, dev):
    """Capture chunk() for a fixed batch of nb tiles (the last batch repeats its last tile: the duplicate writes the same values) and replay it
    per batch. cuFFT plans are created by the warm-up run, which is also the first real batch."""
    static = torch.zeros((nb, 2), dtype=torch.int32, device=dev)

    def fill(org_c, orgt_c):
        pad = nb - len(org_c)
        o = list(org_c) + [org_c[-1]] * pad
        static.copy_(torch.tensor(o, dtype=torch.int32), non_blocking=False)
        return o

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        o0 = fill(*batches[0])
        chunk(o0, static, out)          # warm-up: plans, allocator pools
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        chunk(o0, static, out)
    for b in batches:
        fill(*b)
        g.replay()
    torch.cuda.synchronize()


def masked_ncc_v2(fm, sq, q, mask, n_out_h=None, n_out_w=None, impl="full", allow=None, **opts):
    """See the module docstring. impl: "full" | "tiled" | "tiled_mixed" | "tiled_graph". opts of the tiled versions: T (tile, power of 2; default
    chosen from the query; "best": least estimated bytes, best_tile()), tiles_per_batch (default from max_mb, 384), use_kernels (True), skip_zero (True), fill (-inf outside allow), stats (dict
    filled with tile counts, estimated peak bytes, ...); of tiled_mixed also check_overflow (True: a batch whose fp16 numerator is not finite is
    redone in float32); of full: fused (use masked_ncc_fused)."""
    h, w = mask.shape
    C, H, W = fm.shape
    Ho = H - h + 1 if n_out_h is None else n_out_h
    Wo = W - w + 1 if n_out_w is None else n_out_w
    if impl == "full":
        return _full(fm, sq, q, mask, Ho, Wo, **opts)
    if impl in ("tiled", "tiled_graph", "tiled_mixed"):
        return _tiled(fm, sq, q, mask, Ho, Wo, allow=allow, mixed=impl == "tiled_mixed", graph=impl == "tiled_graph", **opts)
    raise ValueError(f"unknown impl {impl!r}; one of {list(VERSIONS)}")
