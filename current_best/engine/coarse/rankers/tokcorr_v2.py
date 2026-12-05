"""speed_v2 / tokcorr: faster versions of the token search's map correlation (MapFFT.many) and of its robust re-rank.

Part A  MapFFTv2(M, impl=...): the same many() contract as dino_tokens.MapFFT, other storage / arithmetic for the cached map spectra.
Part B  rerank_robust_v2(P, m, M, ys, xs, pad, q, impl="torch" | "fused"): windows_at + rerank_robust, or one fused CUDA kernel.
Nothing here is imported by the pipeline; the baseline (MapFFT, windows_at, rerank_robust) is untouched and reachable as impl="bmm" / "torch".

Why: at 100 m the cached map spectra are about 2.7 GB (T * (T / 2 + 1) frequencies x 128 channels x tiles, complex64) and every group of 8 versions
re-reads all of it: with 19 versions that is 3 passes, with 86 versions 11 passes. At V = 8 the product does 8 flop per byte read (a complex
MAC is 8 flop on 8 bytes of map spectrum per version): on the Orin NX (102 GB/s, 0.63 TFLOPS fp32, ~5 TFLOPS fp16 tensor) that is memory-bound
for every fp16 variant and about balanced for fp32. Halving the bytes (half) and raising V per pass (group=) are the two levers; tile skipping removes work.

VERSIONS (all behind the `impl` string; "exact" = same results up to float rounding, "changes" = needs an accuracy A/B on real data)
"""
import contextlib
import math

import torch
import torch.nn.functional as F

import coarse.rankers.dino_tokens as DT
from coarse.rankers.dino_tokens import MapFFT, rerank_robust, windows_at

VERSIONS = {
    "bmm": ("exact", "the current MapFFT: complex64 cached spectra, one complex torch.bmm per frequency (baseline)"),
    "planar": ("exact", "re / im float32 planes, one real bmm (4M: [kr -ki; ki kr] @ [mr; mi]), TF32 explicitly off; same bytes as bmm"),
    "planar3m": ("exact", "3M / Karatsuba: p1 = kr mr, p2 = ki mi, p3 = (kr + ki)(mr + mi); 25 % fewer FLOPs but 1.5x the cached bytes (a third plane), "
                          "and im = p3 - p1 - p2 loses a little precision to cancellation (~1e-6 relative to the largest term); not a win when memory-bound"),
    "planar_tf32": ("changes", "planar with TF32 tensor cores allowed (10-bit mantissa inputs, fp32 accumulation): ~1e-3 relative"),
    "half": ("changes", "cached spectra as float16 planes (half the bytes), fp16 tensor-core bmm with fp32 output; per-(frequency, tile) scale"),
    "half_bf16": ("changes", "as half with bfloat16 planes: no scale needed (fp32 range), 8-bit mantissa so ~4x the rounding error of fp16"),
}
TILE_SKIP = ("exact for allowed outputs", "allow_tiles=...: map tiles whose valid outputs are all disallowed are not transformed, stored or "
                                          "multiplied; outputs in those tiles are 0 (the validity-count map is 0 there too, so correlate_many gives nan)")


@contextlib.contextmanager
def tf32(allow):
    """Scoped TF32 switch for fp32 matmul. Uses torch.backends.cuda.matmul.fp32_precision ("tf32" / "ieee") where it exists (torch >= 2.9), else the legacy
    allow_tf32 flag; the two APIs must not be mixed in one process (torch raises)."""
    mm = torch.backends.cuda.matmul
    if hasattr(mm, "fp32_precision"):
        old = mm.fp32_precision
        mm.fp32_precision = "tf32" if allow else "ieee"
        try:
            yield
        finally:
            mm.fp32_precision = old
    else:
        old = mm.allow_tf32
        mm.allow_tf32 = bool(allow)
        try:
            yield
        finally:
            mm.allow_tf32 = old


def geometry(H, W, kernel_pad, tile=None):
    """-> dict(pad, T, B, ny, nx, pad_h, pad_w): the tiling MapFFT chooses for a (H, W) crop and kernels with up to `kernel_pad` = n - 1."""
    pad = int(kernel_pad * 1.25) + 1
    T = DT.TILE if tile is None else tile
    while T < 2 * pad:
        T *= 2
    B = T - pad
    ny, nx = -(-(H + pad) // B), -(-(W + pad) // B)
    return dict(pad=pad, T=T, B=B, ny=ny, nx=nx, pad_h=(ny - 1) * B + T - pad - H, pad_w=(nx - 1) * B + T - pad - W)


def circle_allow(H, W, n, radius_tok, centre=None):
    """Bool mask over a (H + n - 1, W + n - 1) score map (dino_tokens.Locator._geometry's grid): photo centres within radius_tok tokens of `centre`
    (default the crop centre), in tokens."""
    pad = n - 1
    cy, cx = (H / 2, W / 2) if centre is None else centre
    ii = torch.arange(H + pad).float() - pad + n / 2
    jj = torch.arange(W + pad).float() - pad + n / 2
    return torch.hypot(ii[:, None] - cy, jj[None, :] - cx) <= radius_tok


def tile_mask_from_allow(allows, B, ny, nx):
    """allows: a bool mask (h, w) or a list of them (any sizes, output index space, ORed) -> bool (ny, nx): tiles that hold an allowed output."""
    if torch.is_tensor(allows):
        allows = [allows]
    out = torch.zeros(ny, nx, dtype=torch.bool)
    for a in allows:
        a = torch.as_tensor(a, dtype=torch.bool).cpu()
        full = torch.zeros(ny * B, nx * B, dtype=torch.bool)
        h, w = min(a.shape[0], ny * B), min(a.shape[1], nx * B)
        full[:h, :w] = a[:h, :w]
        out |= full.reshape(ny, B, nx, B).any(3).any(1)
    return out


FALLBACK_LOG = []      # audit 5 Dec: what fell back to lower precision in this process, once each


def _say_fallback(msg):
    if msg not in FALLBACK_LOG:
        FALLBACK_LOG.append(msg)
        import sys
        print(f"PRECISION FALLBACK: {msg}", file=sys.stderr, flush=True)


class MapFFTv2(MapFFT):
    """MapFFT with selectable arithmetic / storage of the cached map spectra (see VERSIONS) and optional tile skipping.

    impl: bmm | planar | planar3m | planar_tf32 | half | half_bf16. cache / group as MapFFT (group = versions per pass over the cached spectra; larger
    raises arithmetic intensity but the transient (frequencies x 2*group x tiles) fp32 accumulator grows: 2.2 GB at group 32, 64 tiles).
    allow_tiles: None | bool mask over score-map positions (h, w) | list of such masks | callable(ny, nx, B) -> bool (ny, nx). It is fixed per
        cache, so it must cover every version later passed to many(); a mask built for the largest kernel, dilated by the pad difference, does.
    half_dtype: torch.float16 (impl "half") or torch.bfloat16 (impl "half_bf16", chosen automatically from impl).
    scale (half only): "pt" = per (frequency, tile) maximum, found by a first FFT pass (prepare costs 2x the FFTs, exact range use; default),
        "l1" = per tile, max over channels of the tile's L1 norm (one pass, a looser bound: small frequencies keep fewer bits).
    emulate_fp16_out (half, CPU only): round the GEMM output to the storage dtype as the GPU fallback (no out_dtype) would.
    Half-precision storage requires cache=True unless scale="l1".
    """

    def __init__(self, M, impl="bmm", cache=True, group=8, allow_tiles=None, scale="pt", emulate_fp16_out=False):
        super().__init__(M, cache=cache, group=group)
        if impl not in VERSIONS:
            raise ValueError(f"impl {impl!r} not in {sorted(VERSIONS)}")
        if scale not in ("pt", "l1"):
            raise ValueError("scale: pt | l1")
        self.impl, self.allow_tiles, self.scale, self.emulate_fp16_out = impl, allow_tiles, scale, emulate_fp16_out
        self.half = impl.startswith("half")
        self.sdtype = torch.bfloat16 if impl == "half_bf16" else torch.float16
        self.use_scale = impl == "half"
        if self.half and not cache and self.use_scale and scale == "pt":
            raise ValueError("half storage with scale='pt' needs cache=True")
        self.act, self.sm, self.nplanes, self.out32_ok = None, None, {"planar3m": 3}.get(impl, 2), True

    # ---- spectra ----------------------------------------------------------------------------------------------------------
    def _tiles_x(self, i, c):
        x = F.pad(self.M[i:i + c], (self.pad, self.pad_w, self.pad, self.pad_h))
        u = x.unfold(1, self.T, self.B).unfold(2, self.T, self.B).flatten(1, 2)       # (c, ny * nx, T, T)
        return u if self.act is None else u[:, self.act]

    def _spec(self, i, c):
        """Complex spectra of channels i..i+c of the active tiles: (T * (T / 2 + 1), c, tiles)."""
        f = torch.fft.rfft2(self._tiles_x(i, c))
        return f.permute(2, 3, 0, 1).reshape(-1, f.shape[0], f.shape[1])

    def _planes(self, fc, sm=None):
        """complex (P, c, nt) -> stacked real planes (P, nplanes * c, nt) in the storage dtype."""
        re, im = fc.real, fc.imag
        if self.impl == "bmm":
            return fc
        if self.impl == "planar3m":
            return torch.cat([re, im, re + im], 1)
        p = torch.cat([re, im], 1)
        if self.half:
            if sm is not None:
                p = p / sm
            p = p.to(self.sdtype)
        return p

    def _prepare(self, pad):
        H, W = self.M.shape[1:]
        g = geometry(H, W, pad)
        self.f, self.sm, self.pad, self.T, self.B, self.ny, self.nx, self.pad_h, self.pad_w = (None, None, g["pad"], g["T"], g["B"], g["ny"], g["nx"],
                                                                                                g["pad_h"], g["pad_w"])
        self.act = self._active()
        self.nt = self.ny * self.nx if self.act is None else len(self.act)
        if self.half and self.use_scale and self.scale == "l1":
            self.sm = self._l1_scale()
        if not self.cache:
            return
        P, C = self.T * (self.T // 2 + 1), len(self.M)
        dt = torch.complex64 if self.impl == "bmm" else (self.sdtype if self.half else torch.float32)
        if self.nt == 0:
            self.f = torch.empty(P, C * self.nplanes if self.impl != "bmm" else C, 0, dtype=dt, device=self.M.device)
            return
        if self.half and self.use_scale and self.scale == "pt":
            sm = None
            for i in range(0, C, DT.FFT_CHUNK):                    # pass 1: the largest |re|, |im| over channels per (frequency, tile)
                fc = self._spec(i, min(DT.FFT_CHUNK, C - i))
                a = torch.maximum(fc.real.abs().amax(1), fc.imag.abs().amax(1))
                sm = a if sm is None else torch.maximum(sm, a)
            self.sm = torch.where(sm > 0, sm, torch.ones_like(sm))[:, None, :]           # (P, 1, tiles)
        if self.impl == "bmm":
            self.f = torch.empty(P, C, self.nt, dtype=dt, device=self.M.device)
        else:
            self.f = torch.empty(P, self.nplanes * C, self.nt, dtype=dt, device=self.M.device)
        for i in range(0, C, DT.FFT_CHUNK):
            c = min(DT.FFT_CHUNK, C - i)
            fc = self._spec(i, c)
            if self.impl == "bmm":
                self.f[:, i:i + c] = fc
            else:
                re, im = fc.real, fc.imag
                sm = self.sm if (self.half and self.use_scale) else None
                if sm is not None:
                    re, im = re / sm, im / sm
                self.f[:, i:i + c] = re.to(dt)
                self.f[:, C + i:C + i + c] = im.to(dt)
                if self.impl == "planar3m":
                    self.f[:, 2 * C + i:2 * C + i + c] = (re + im).to(dt)

    def _active(self):
        a = self.allow_tiles
        if a is None:
            return None
        if callable(a):
            tm = torch.as_tensor(a(self.ny, self.nx, self.B), dtype=torch.bool).cpu()
            assert tm.shape == (self.ny, self.nx), "allow_tiles callable must return (ny, nx)"
        else:
            tm = tile_mask_from_allow(a, self.B, self.ny, self.nx)
        self.tile_mask = tm
        return tm.flatten().nonzero().flatten().to(self.M.device)

    def _l1_scale(self):
        sm = None
        for i in range(0, len(self.M), DT.FFT_CHUNK):
            a = self._tiles_x(i, min(DT.FFT_CHUNK, len(self.M) - i)).abs().sum((-1, -2))      # (c, nt)
            a = a.amax(0)
            sm = a if sm is None else torch.maximum(sm, a)
        return torch.where(sm > 0, sm, torch.ones_like(sm))[None, None, :]

    @property
    def tile_fraction(self):
        """Share of the map tiles that are transformed / stored / multiplied (1.0 without skipping)."""
        return self.nt / (self.ny * self.nx)

    # ---- the product ------------------------------------------------------------------------------------------------------
    def _bmm32(self, a, b):
        """(P, 2V, 2c) x (P, 2c, nt), half-precision inputs -> float32. GPU: fp32 accumulation and fp32 output through bmm(out_dtype=float32) (torch >= 2.8);
        if that op is missing, a half-precision output (one rounding of each sum to the storage dtype: relative 2^-11 for fp16, 2^-8 for bf16) then
        .float(). CPU: float32 math on the already-rounded inputs, which is what the tensor core accumulates; emulate_fp16_out rounds the output the way
        the fallback does. audit 5 Dec: the fallback is said once (FALLBACK_LOG), and an out-of-memory error is raised, not taken as a missing op
        (it used to drop this map to the low-precision path for good, silently)."""
        if a.is_cuda:
            if self.out32_ok:
                try:
                    return torch.bmm(a, b, out_dtype=torch.float32)
                except torch.OutOfMemoryError:
                    raise
                except (RuntimeError, TypeError) as e:
                    self.out32_ok = False
                    _say_fallback(f"tokcorr_v2 {self.impl}: bmm(out_dtype=float32) unavailable ({type(e).__name__}: {str(e)[:120]}); "
                                  f"sums rounded to {self.sdtype} before float32")
            return torch.bmm(a, b).float()
        r = torch.bmm(a.float(), b.float())
        return r.to(self.sdtype).float() if self.emulate_fp16_out else r

    def _product(self, kc, mp, c):
        """kc complex (P, V, c) kernel spectra, mp the stored planes of the same c channels -> complex64 (P, V, nt)."""
        V = kc.shape[1]
        if self.impl == "bmm":
            return torch.bmm(kc, mp)
        kr, ki = kc.real, kc.imag
        if self.impl == "planar3m":
            with tf32(False):
                kr, ki = kr.contiguous(), ki.contiguous()
                p1, p2 = torch.bmm(kr, mp[:, :c]), torch.bmm(ki, mp[:, c:2 * c])
                p3 = torch.bmm(kr + ki, mp[:, 2 * c:])
            return torch.complex(p1 - p2, p3 - p1 - p2)
        k2 = torch.cat([torch.cat([kr, -ki], 2), torch.cat([ki, kr], 2)], 1)             # (P, 2V, 2c): rows re = [kr, -ki], im = [ki, kr]
        if not self.half:
            with tf32(self.impl == "planar_tf32"):
                o = torch.bmm(k2, mp)
        else:
            if self.use_scale:
                sk = k2.abs().amax(2, keepdim=True)                                    # (P, 2V, 1) per output row; rows re / im share the pair's scale
                sk = torch.maximum(sk[:, :V], sk[:, V:])
                sk = torch.where(sk > 0, sk, torch.ones_like(sk))
                sk2 = torch.cat([sk, sk], 1)
                k2 = k2 / sk2
            o = self._bmm32(k2.to(self.sdtype), mp)
            if self.use_scale:
                o = o * sk2 * self.sm
        return torch.complex(o[:, :V], o[:, V:])

    def _plane_chunk(self, i, c):
        fc = self._spec(i, c)
        return self._planes(fc, self.sm if (self.half and self.use_scale) else None)

    # ---- the contract -------------------------------------------------------------------------------------------------------
    def many(self, Ks):
        """Kernels (C, n_i, n_i) -> list of F.conv2d(M[None], K_i[None], padding=n_i - 1)[0, 0] (zeros in skipped tiles)."""
        H, W = self.M.shape[1:]
        pads = [K.shape[-1] - 1 for K in Ks]
        if max(pads) > self.pad or (self.f is None and self.cache):
            self._prepare(max(pads))
        if self.impl == "bmm" and self.act is None:
            return MapFFT.many(self, Ks)
        T, P, C, out = self.T, self.T * (self.T // 2 + 1), len(self.M), []
        step = C if self.cache else DT.FFT_CHUNK
        for g in range(0, len(Ks), self.group):
            grp, acc = Ks[g:g + self.group], 0
            if self.nt > 0:
                for i in range(0, C, step):
                    c = min(step, C - i)
                    k = torch.empty(P, len(grp), c, dtype=torch.complex64, device=self.M.device)
                    for j, K in enumerate(grp):
                        for a in range(i, i + c, DT.FFT_CHUNK):
                            b = min(a + DT.FFT_CHUNK, i + c)
                            k[:, j, a - i:b - i] = torch.fft.rfft2(K[a:b].flip((1, 2)), s=(T, T)).permute(1, 2, 0).reshape(P, b - a)
                    mp = self.f if self.cache else self._plane_chunk(i, c)
                    acc = acc + self._product(k, mp, c)
                del k
                y = torch.fft.irfft2(acc.reshape(T, T // 2 + 1, len(grp), -1).permute(2, 3, 0, 1), s=(T, T))[:, :, self.pad:, self.pad:]
                if self.act is not None:
                    full = y.new_zeros(len(grp), self.ny * self.nx, self.B, self.B)
                    full[:, self.act] = y
                    y = full
            else:
                y = torch.zeros(len(grp), self.ny * self.nx, self.B, self.B, device=self.M.device)
            y = y.reshape(len(grp), self.ny, self.nx, self.B, self.B).permute(0, 1, 3, 2, 4).reshape(len(grp), self.ny * self.B, self.nx * self.B)
            out += [y[j, :H + p, :W + p] for j, p in enumerate(pads[g:g + self.group])]
        return out


# ---- planning numbers -----------------------------------------------------------------------------------------------------
ORIN = dict(bw=102.4e9, fp32=0.63e12, fp16=5.0e12)      # NX 15 W: LPDDR5 bytes/s, fp32 flop/s, fp16 tensor flop/s (CONTEXT.md)


def plan(H=1430, W=1430, n=47, versions=19, group=8, impl="bmm", C=128, active=1.0, tile=256):
    """Bytes and FLOPs of one MapFFT.many() over a (C, H, W) crop with kernels of side n (a dict, no GPU needed).

    cache_read_per_pass: bytes of cached map spectra read by one bmm pass. bytes_per_pass adds the kernel spectra (written, read), the accumulator
    (written, read by irfft) and the irfft output; flops_per_pass counts the bmm (8 flop per complex MAC; 3M: 6) and the FFTs (2.5 N log2 N per rfft2 / irfft2).
    est_ms_* = the roofline lower bounds on the Orin NX numbers above (bandwidth, and arithmetic at fp32 / fp16-tensor peak), not predictions."""
    g = geometry(H, W, n - 1, tile)
    P, ntiles = g["T"] * (g["T"] // 2 + 1), g["ny"] * g["nx"]
    nt = max(0, int(round(ntiles * active)))
    plane_bytes = {"bmm": 8, "planar": 8, "planar_tf32": 8, "planar3m": 12, "half": 4, "half_bf16": 4}[impl]
    cache = P * C * nt * plane_bytes                     # all channels, all stored planes of one frequency-tile
    passes = -(-versions // group)
    V = min(group, versions)
    kspec = P * V * C * 8                                # complex64 kernel spectra, one pass
    acc = P * V * nt * 8
    out = V * nt * g["T"] * g["T"] * 4
    byt = cache + 2 * kspec + 2 * acc + out
    macs = P * V * C * nt
    fl_bmm = macs * (6 if impl == "planar3m" else 8)
    N = g["T"] * g["T"]
    fl_fft = V * C * 2.5 * N * math.log2(N) + V * nt * 2.5 * N * math.log2(N)
    peak = ORIN["fp16"] if impl.startswith("half") else (ORIN["fp32"])
    return dict(impl=impl, H=H, W=W, n=n, versions=versions, group=group, T=g["T"], B=g["B"], tiles=f"{g['ny']}x{g['nx']}", tiles_active=nt, P=P,
                cache_bytes=cache, cache_read_per_pass=cache, passes=passes, bytes_per_pass=byt, bytes_total=byt * passes,
                flops_per_pass=fl_bmm + fl_fft, flops_total=(fl_bmm + fl_fft) * passes, flop_per_cache_byte=fl_bmm / max(cache, 1),
                est_ms_bandwidth=1e3 * byt * passes / ORIN["bw"], est_ms_flops=1e3 * (fl_bmm / peak + fl_fft / ORIN["fp32"]) * passes)


def plan_table(impls=("bmm", "planar3m", "half"), sizes=(430, 800, 1430), ns=(28, 47), versions=(19, 86), groups=(8, 16), active=1.0):
    return [plan(s, s, n, v, g, im, active=active) for im in impls for s in sizes for n in ns for v in versions for g in groups]


# ---- Part B ------------------------------------------------------------------------------------------------------------------
RERANK_VERSIONS = {
    "torch": ("exact", "windows_at (slice copies, 25 spots per chunk as Locator._robust) + rerank_robust (baseline)"),
    "fused": ("exact", "cuda_ops/v2_tokcorr.cu: one block per spot, dot products straight from the map crop (no window tensor), k-th value by "
                       "bitwise search in shared memory; map fp32 or fp16 (fp16 map = the stored dtype read directly; changes results by rounding the map)"),
}


def rerank_robust_v2(P, m, M, ys, xs, pad, q=0.5, impl="torch", chunk=25):
    """P (C, n, n), m (1, n, n), M (C, H, W) crop, ys / xs (K) score-map cells, pad = n - 1 -> (K) scores, as
    cat([rerank_robust(P, m, windows_at(M, ys[i:i+25], xs[i:i+25], n, pad), q) ...]). impl "fused" uses the CUDA kernel when cuda_ops.v2_tokcorr.ops(M.device)
    exists, otherwise falls back to torch (check rerank_robust_v2.last_impl)."""
    n = P.shape[-1]
    if impl == "fused":
        from cuda_ops import v2_tokcorr
        o = v2_tokcorr.ops(M.device)
        if o is not None and n * n <= v2_tokcorr.NMAXC and M.dtype in (torch.float32, torch.float16):
            rerank_robust_v2.last_impl = "fused"
            return o.rerank_robust(P, m, M, ys, xs, pad, q)
    elif impl != "torch":
        raise ValueError("impl: torch | fused")
    rerank_robust_v2.last_impl = "torch"
    Mf = M.float()
    if len(ys) == 0:
        return torch.zeros(0, device=M.device)
    return torch.cat([rerank_robust(P, m, windows_at(Mf, ys[i:i + chunk], xs[i:i + chunk], n, pad), q) for i in range(0, len(ys), chunk)])


rerank_robust_v2.last_impl = None
