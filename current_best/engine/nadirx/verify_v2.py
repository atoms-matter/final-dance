"""verify_z on the GPU (speed_v2 / verifyz). Same inputs and output as fine_bs/nadir/ir_engine.py:verify_z(q, gray, H), a float z or NaN.

    verify_z_v2(q, gray, H, impl="cpu", dev=None)             one placement
    verify_z_many(q, grays, Hs, impl="cpu", dev=None)         the up to 8 candidates of one frame; list of floats

VERSIONS (default "cpu" = what the pipeline runs today; nothing here is wired into the config):
  cpu    the original numpy / OpenCV function.                                                               baseline
  torch  warpPerspective as an exact re-implementation of OpenCV's fixed-point arithmetic, the existing torch  exact (see precision notes)
         cfog, 5x5 erosion, and the 25 shifted NCCs as batched reductions.
  fused  as torch, with cfog_fused (existing kernel) when it is available and the 25 shift x 9 channel NCC in      exact (float32, compensated sums)
         one custom kernel (cuda_ops/v2_verifyz.cu), one launch for all candidates of a frame.
All three give z equal to the CPU z to ~1e-4 absolute (tests/check_verifyz_v2.py, docs/speed_v2/verifyz.md) and NaN in the same cases.

Warp parity with OpenCV. cv2.warpPerspective inverts H (LU, double), and for each output pixel computes in double
X = (M0 x + M1 y + M2) * 32 / W, Y likewise (accumulated per 64 x 16 block as OpenCV does), rounds half to even, splits into integer pixel
(>> 5) and 5-bit fractions, and for uint8 images blends with 4 integer weights summing to 2^15 (round(w * 32768) of the float bilinear weights)
and rounds (sum + 2^14) >> 15; outside the image = 0. The mask warp uses INTER_NEAREST: round(X / W). All of that is reproduced here
(coordinates in float64 on the device). Residual risk: OpenCV's own double arithmetic may use fused multiply-add on some builds; a different
last bit in X flips a rounding only when the exact coordinate lies within ~1e-12 of a 1/32 boundary (not seen in the tests).
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

VERSIONS = {
    "cpu": ("exact", "original numpy/OpenCV verify_z (baseline)"),
    "torch": ("exact", "GPU torch: bit-exact OpenCV warp, torch cfog, erosion, 25 shifted NCCs as batched two-pass reductions"),
    "fused": ("exact", "torch warp + cfog_fused + one custom kernel for the 25 x 9 masked NCC (compensated float32), one launch per frame"),
}

RING = [(int(round(r * np.cos(a))), int(round(r * np.sin(a)))) for r in (16, 24, 32) for a in np.arange(8) * np.pi / 4]
SHIFTS = [(0, 0)] + RING                 # (dx, dy); index 0 is s0
RMAX = 32
BITS, TAB = 5, 32
BAND = 40


# ---------------------------------------------------------------------------------------------------------------------------------
# baseline: the original function, copied verbatim (cfog_rank.cfog inlined) so that it runs without the vendored package's heavy imports
def _cfog_np(gray, bins, sigma):
    g = gray.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    th = np.pi * np.arange(bins) / bins
    f = np.empty((bins,) + g.shape, np.float32)
    for c, t in enumerate(th):
        f[c] = cv2.GaussianBlur(np.abs(gx * np.cos(t) + gy * np.sin(t)), (0, 0), sigma)
    del gx, gy
    prev, first = f[-1].copy(), f[0].copy()
    for c in range(bins):
        cur = f[c].copy()
        f[c] = (prev + cur + (f[c + 1] if c + 1 < bins else first)) / 3
        prev = cur
    n = np.zeros(g.shape, np.float32)
    for c in range(bins):
        n += f[c] ** 2
    n = np.sqrt(n) + 1e-6
    for c in range(bins):
        f[c] /= n
    return f


def verify_z_cpu(q, gray, H):
    """Verbatim copy of ir_engine.verify_z (only `cr.cfog` is the inlined copy above)."""
    Hh, Ww = gray.shape
    qw = cv2.warpPerspective(q, H, (Ww, Hh), flags=cv2.INTER_LINEAR)
    m0 = (cv2.warpPerspective((q > 0).astype(np.uint8), H, (Ww, Hh), flags=cv2.INTER_NEAREST) > 0) & (gray > 0)
    ys, xs = np.nonzero(m0)
    if len(ys) < 500:
        return float("nan")
    y0, y1, x0, x1 = max(0, ys.min() - 40), min(Hh, ys.max() + 41), max(0, xs.min() - 40), min(Ww, xs.max() + 41)
    Fq, Fc = _cfog_np(qw[y0:y1, x0:x1], 9, 1.0), _cfog_np(gray[y0:y1, x0:x1], 9, 1.0)
    M = cv2.erode(m0[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def at(dx, dy):
        Fs, Ms = np.roll(np.roll(Fq, dy, 1), dx, 2), np.roll(np.roll(M, dy, 0), dx, 1)
        if dy > 0: Ms[:dy] = False
        elif dy < 0: Ms[dy:] = False
        if dx > 0: Ms[:, :dx] = False
        elif dx < 0: Ms[:, dx:] = False
        if Ms.sum() < 200:
            return float("nan")
        v = []
        for a, b in zip(Fs, Fc):
            a, b = a[Ms], b[Ms]; a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
            v.append((a * b).sum() / d if d > 0 else 0.0)
        return float(np.mean(v))
    s0 = at(0, 0); ring = np.array([at(dx, dy) for dx, dy in RING]); ring = ring[np.isfinite(ring)]
    if len(ring) < 4 or not np.isfinite(s0) or ring.std() <= 0:
        return float("nan")
    return float((s0 - ring.mean()) / ring.std())


def _verify_z_original():
    """The real ir_engine.verify_z when the vendored package imports, else the verbatim copy."""
    try:
        for p in (REPO / "fine_bs", REPO / "fine_bs" / "scripts"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from nadir.ir_engine import verify_z
        return verify_z
    except Exception:
        return verify_z_cpu


# ---------------------------------------------------------------------------------------------------------------------------------
# OpenCV-exact warpPerspective
_TABS = {}


def _tab(dev):
    """OpenCV's 8-bit bilinear table: (1024, 4) int32, entry (fy * 32 + fx) = round(w * 2^15) of the float weights in the order (y0x0, y0x1, y1x0, y1x1)."""
    k = str(dev)
    if k not in _TABS:
        f = np.arange(TAB, dtype=np.float32) * np.float32(1.0 / TAB)
        wy = np.stack([np.float32(1) - f, f], 1)
        wx = wy
        t = np.zeros((TAB * TAB, 4), np.int32)
        for i in range(TAB):
            for j in range(TAB):
                v = [wy[i, a] * wx[j, b] for a in range(2) for b in range(2)]
                t[i * TAB + j] = np.rint(np.asarray(v, np.float32) * np.float32(32768.0)).astype(np.int32)
        assert (t.sum(1) == 32768).all()      # always true for the bilinear table, so OpenCV's "fix the sum" step never fires
        _TABS[k] = torch.from_numpy(t).to(dev)
    return _TABS[k]


def _inverse(H):
    """The matrix cv2.warpPerspective actually uses: H converted to double and inverted with cv2.invert (LU)."""
    return cv2.invert(np.asarray(H, np.float64).reshape(3, 3), flags=cv2.DECOMP_LU)[1]


def _coords(Mi, Hh, Ww, nearest, dev):
    """OpenCV's integer source coordinates for every output pixel: nearest -> (X, Y) pixels; linear -> (X, Y) in 1/32 pixel. int64 tensors (Hh, Ww)."""
    bh0 = min(16, Hh)
    bw0 = min(1024 // bh0, Ww)
    x = torch.arange(Ww, dtype=torch.float64, device=dev)[None, :]
    y = torch.arange(Hh, dtype=torch.float64, device=dev)[:, None]
    xb = torch.div(x, bw0, rounding_mode="floor") * bw0        # block origin: OpenCV adds M*x1 to a per-block start
    x1 = x - xb
    X0 = Mi[0] * xb + Mi[1] * y + Mi[2]
    Y0 = Mi[3] * xb + Mi[4] * y + Mi[5]
    W0 = Mi[6] * xb + Mi[7] * y + Mi[8]
    W = W0 + Mi[6] * x1
    one = 1.0 if nearest else float(TAB)
    W = torch.where(W != 0, one / torch.where(W != 0, W, torch.ones_like(W)), torch.zeros_like(W))
    lo, hi = float(-2 ** 31), float(2 ** 31 - 1)
    fX = ((X0 + Mi[0] * x1) * W).clamp(lo, hi)
    fY = ((Y0 + Mi[3] * x1) * W).clamp(lo, hi)
    return torch.round(fX).to(torch.int64), torch.round(fY).to(torch.int64)      # torch.round = half to even = cvRound


_MODE = {}


def _fma(a, b, c):
    """float32 fused multiply-add (one rounding): exact product in float64, then add and round."""
    return (a.double() * b.double() + c.double()).float()


def _coords_f32(Mi, Hh, Ww, dev):
    """Source coordinates as newer OpenCV builds compute them (float32 SIMD with fused multiply-add; found by matching cv2 4.13 output, 0 differing
    pixels in the probes): X = fma(M0, x, fma(M1, y, M2)), Y likewise, W = fma(M6, x, fma(M7, y, M8)), sx = X * (1 / W)."""
    m = [torch.tensor(v, dtype=torch.float32, device=dev) for v in Mi]
    x = torch.arange(Ww, dtype=torch.float32, device=dev)[None, :]
    y = torch.arange(Hh, dtype=torch.float32, device=dev)[:, None]
    W = _fma(m[6], x, _fma(m[7], y, m[8]))
    Wi = torch.where(W != 0, 1.0 / torch.where(W != 0, W, torch.ones_like(W)), torch.zeros_like(W))
    sx = _fma(m[0], x, _fma(m[1], y, m[2])) * Wi
    sy = _fma(m[3], x, _fma(m[4], y, m[5])) * Wi
    return sx, sy


def _warp_linear_mode(q, Mi, Hh, Ww, dev, mode):
    hq, wq = q.shape
    qp = F.pad(q.to(torch.int32) if q.dtype == torch.uint8 else q.to(torch.float32), (2, 2, 2, 2))
    flat = qp.reshape(-1)
    pw = wq + 4
    if mode == "fixed5":
        X, Y = _coords(Mi, Hh, Ww, False, dev)
        sx = (X >> BITS).clamp(-32768, 32767).clamp(-2, wq)
        sy = (Y >> BITS).clamp(-32768, 32767).clamp(-2, hq)
        ph = (Y & (TAB - 1)) * TAB + (X & (TAB - 1))
        i00 = (sy + 2) * pw + (sx + 2)
        if q.dtype == torch.uint8:
            t = _tab(dev)[ph]                                     # (Hh, Ww, 4) int32
            acc = t[..., 0] * flat[i00] + t[..., 1] * flat[i00 + 1] + t[..., 2] * flat[i00 + pw] + t[..., 3] * flat[i00 + pw + 1]
            return ((acc + (1 << 14)) >> 15).clamp(0, 255).to(torch.uint8)
        fx = (ph % TAB).to(torch.float32) / TAB
        fy = (ph // TAB).to(torch.float32) / TAB
    else:
        fsx, fsy = _coords_f32(Mi, Hh, Ww, dev)
        fsx, fsy = fsx.nan_to_num(0.0).clamp(-3.0, wq + 2.0), fsy.nan_to_num(0.0).clamp(-3.0, hq + 2.0)
        x0, y0 = torch.floor(fsx), torch.floor(fsy)
        fx, fy = fsx - x0, fsy - y0
        sx, sy = x0.to(torch.int64).clamp(-2, wq), y0.to(torch.int64).clamp(-2, hq)
        i00 = (sy + 2) * pw + (sx + 2)
    a, b, c, d = flat[i00].float(), flat[i00 + 1].float(), flat[i00 + pw].float(), flat[i00 + pw + 1].float()
    t0 = a + fx * (b - a)
    t1 = c + fx * (d - c)
    v = t0 + fy * (t1 - t0)
    return torch.floor(v + 0.5).clamp(0, 255).to(torch.uint8) if q.dtype == torch.uint8 else v.to(q.dtype)      # ties go up, as cv2 does


def _detect_mode():
    """Which arithmetic this process's cv2.warpPerspective uses for uint8 INTER_LINEAR: "fixed5" (classic OpenCV: 5-bit fractions, 15-bit weights)
    or "float" (newer builds: float32 coordinates and weights). Decided once by comparing cv2 with both emulations on a small probe."""
    if "m" not in _MODE:
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, (90, 110), dtype=np.uint8)
        Hm = np.array([[1.1, 0.1, 9.37], [0.05, 1.2, 20.81], [1e-4, -5e-5, 1.0]])
        ref = cv2.warpPerspective(img, Hm, (160, 140), flags=cv2.INTER_LINEAR).astype(np.int32)
        Mi = [float(v) for v in _inverse(Hm).reshape(-1)]
        t = torch.from_numpy(img)
        err = {m: int((torch.from_numpy(ref) - _warp_linear_mode(t, Mi, 140, 160, "cpu", m).to(torch.int32)).abs().sum()) for m in ("fixed5", "float")}
        _MODE["m"] = min(err, key=err.get)
        _MODE["err"] = err
    return _MODE["m"]


def warp_linear(q, H, Hh, Ww, dev, mode=None):
    """cv2.warpPerspective(q, H, (Ww, Hh), INTER_LINEAR) (BORDER_CONSTANT 0) for a uint8 q, as a uint8 tensor on dev.
    mode "fixed5": OpenCV's classic fixed-point arithmetic, bit exact with such builds. "float": newer builds' float32 arithmetic, reproduced to
    (0 differing pixels in the probes on cv2 4.13). None: detect which one cv2 here uses (_detect_mode). Other dtypes: float weights."""
    q = torch.as_tensor(q).to(dev)
    Mi = [float(v) for v in _inverse(H).reshape(-1)]
    return _warp_linear_mode(q, Mi, Hh, Ww, dev, mode or _detect_mode())


def warp_nearest_mask(posq, H, Hh, Ww, dev):
    """cv2.warpPerspective((q > 0).astype(uint8), H, (Ww, Hh), INTER_NEAREST) > 0 as a bool tensor; posq = (q > 0) bool tensor on dev."""
    Mi = [float(v) for v in _inverse(H).reshape(-1)]
    X, Y = _coords(Mi, Hh, Ww, True, dev)
    hq, wq = posq.shape
    X = X.clamp(-32768, 32767)
    Y = Y.clamp(-32768, 32767)
    ins = (X >= 0) & (X < wq) & (Y >= 0) & (Y < hq)
    idx = Y.clamp(0, hq - 1) * wq + X.clamp(0, wq - 1)
    return posq.reshape(-1)[idx] & ins


# ---------------------------------------------------------------------------------------------------------------------------------
def _cfog(img, fused):
    import coarse.rankers.cfog as CF
    if fused:
        import cuda_ops
        if cuda_ops.ops(img.device) is not None:
            return CF.cfog_fused(img.float())
    return CF.cfog(img.float())


def _erode5(m):
    """cv2.erode(m, ones(5, 5)) with OpenCV's default border (outside counts as set): m (h, w) bool -> bool."""
    x = 1.0 - m.float()[None, None]
    return F.max_pool2d(x, 5, 1, 2)[0, 0] == 0


def _ncc_torch(Fq, Fc, M, chunk):
    """Values (25,) float32 = mean over the 9 channels of the masked NCC at each shift, and counts (25,) int. Two-pass (centred) sums,
    `chunk` shifts at a time (chunk = 25: all shifts at once, ~25 x 9 x h x w floats per temporary)."""
    c9, h, w = Fq.shape
    Fcp = F.pad(Fc, (RMAX,) * 4)
    Vp = F.pad(torch.ones(h, w, device=Fc.device), (RMAX,) * 4)
    Mf = M.float()
    vals, cnts = [], []
    for s0 in range(0, len(SHIFTS), chunk):
        sh = SHIFTS[s0:s0 + chunk]
        Fcs = torch.stack([Fcp[:, RMAX + dy:RMAX + dy + h, RMAX + dx:RMAX + dx + w] for dx, dy in sh])      # (S, 9, h, w): Fc[c, p + d]
        mp = (torch.stack([Vp[RMAX + dy:RMAX + dy + h, RMAX + dx:RMAX + dx + w] for dx, dy in sh]) * Mf[None])[:, None]   # (S, 1, h, w)
        n = mp.sum((1, 2, 3))
        sa = (mp * Fq[None]).sum((2, 3))
        sb = (mp * Fcs).sum((2, 3))
        nn = n[:, None].clamp_min(1)
        a = (Fq[None] - (sa / nn)[..., None, None]) * mp
        b = (Fcs - (sb / nn)[..., None, None]) * mp
        saa, sbb, sab = (a * a).sum((2, 3)), (b * b).sum((2, 3)), (a * b).sum((2, 3))
        d = torch.sqrt(saa * sbb)
        v = torch.where(d > 0, sab / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
        vals.append(v.mean(1))
        cnts.append(n)
        del Fcs, mp, a, b
    return torch.cat(vals), torch.cat(cnts)


def _finish(vals, cnts):
    """vals (25,), cnts (25,) numpy -> z, with verify_z's NaN rules (float64 as the original)."""
    v = np.where(cnts < 200, np.nan, vals.astype(np.float64))
    s0, ring = v[0], v[1:]
    ring = ring[np.isfinite(ring)]
    if len(ring) < 4 or not np.isfinite(s0) or ring.std() <= 0:
        return float("nan")
    return float((s0 - ring.mean()) / ring.std())


def _device(dev):
    if dev is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(dev)


def verify_z_many(q, grays, Hs, impl="cpu", dev=None, chunk=5):
    """verify_z for several (gray, H) placements of the same query q; list of floats. torch / fused: two host syncs in total (the footprint boxes,
    then the 25 NCCs of every candidate)."""
    if impl == "cpu":
        f = _verify_z_original()
        return [float(f(q, g, np.asarray(H, np.float64))) for g, H in zip(grays, Hs)]
    assert impl in ("torch", "fused"), impl
    dev = _device(dev)
    qt = torch.as_tensor(np.ascontiguousarray(q)).to(dev)
    posq = qt > 0
    n = len(grays)
    st, work = [], []
    for g, H in zip(grays, Hs):
        gt = torch.as_tensor(np.ascontiguousarray(g)).to(dev)
        Hh, Ww = gt.shape
        qw = warp_linear(qt, H, Hh, Ww, dev)
        m0 = warp_nearest_mask(posq, H, Hh, Ww, dev) & (gt > 0)
        cols, rows = m0.any(0), m0.any(1)
        ar_x, ar_y = torch.arange(Ww, device=dev), torch.arange(Hh, device=dev)
        big = 1 << 30
        st.append(torch.stack([m0.sum().to(torch.int64), torch.where(rows, ar_y, big).min(), torch.where(rows, ar_y, -1).max(),
                               torch.where(cols, ar_x, big).min(), torch.where(cols, ar_x, -1).max()]))
        work.append((gt, qw, m0, Hh, Ww))
    S = torch.stack(st).cpu().numpy()                                          # sync 1
    out = [float("nan")] * n
    live = []
    for i in range(n):
        if S[i, 0] < 500:
            continue
        Hh, Ww = work[i][3], work[i][4]
        y0, y1, x0, x1 = max(0, S[i, 1] - BAND), min(Hh, S[i, 2] + BAND + 1), max(0, S[i, 3] - BAND), min(Ww, S[i, 4] + BAND + 1)
        gt, qw, m0 = work[i][0], work[i][1], work[i][2]
        Fq, Fc = _cfog(qw[y0:y1, x0:x1], impl == "fused"), _cfog(gt[y0:y1, x0:x1], impl == "fused")
        M = _erode5(m0[y0:y1, x0:x1])
        live.append((i, Fq.contiguous(), Fc.contiguous(), M))
    if not live:
        return out
    if impl == "fused":
        import cuda_ops.v2_verifyz as VK
        K = VK.ops(dev)
    else:
        K = None
    if K is not None:
        desc, offF, offM = [], 0, 0
        for _, Fq, Fc, M in live:
            _, h, w = Fq.shape
            desc.append([h, w, offF, offM])
            offF += 9 * h * w
            offM += h * w
        flatq = torch.cat([f[1].reshape(-1) for f in live])
        flatc = torch.cat([f[2].reshape(-1) for f in live])
        flatm = torch.cat([f[3].reshape(-1).to(torch.uint8) for f in live])
        d = torch.tensor(desc, dtype=torch.int32, device=dev)
        sh = torch.tensor(SHIFTS, dtype=torch.int32, device=dev)
        o = torch.empty((len(live), len(SHIFTS), 9), dtype=torch.float32, device=dev)
        c = torch.empty((len(live), len(SHIFTS)), dtype=torch.int32, device=dev)
        K.ncc(flatq, flatc, flatm, d, sh, o, c, len(live))
        vals, cnts = o.mean(2).cpu().numpy(), c.cpu().numpy()                    # sync 2
    else:
        res = [_ncc_torch(Fq, Fc, M, chunk) for _, Fq, Fc, M in live]
        vals = torch.stack([r[0] for r in res]).cpu().numpy()                      # sync 2
        cnts = torch.stack([r[1] for r in res]).cpu().numpy()
    for k, (i, *_r) in enumerate(live):
        out[i] = _finish(vals[k], cnts[k])
    return out


def verify_z_v2(q, gray, H, impl="cpu", dev=None, chunk=5):
    """verify_z(q, gray, H) -> z (float, NaN when the footprint is too small), computed by `impl` (see VERSIONS)."""
    return verify_z_many(q, [gray], [H], impl=impl, dev=dev, chunk=chunk)[0]
