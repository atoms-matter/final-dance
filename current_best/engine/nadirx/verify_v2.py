import cv2
import numpy as np
import torch
import torch.nn.functional as F

RING = [(int(round(r * np.cos(a))), int(round(r * np.sin(a)))) for r in (16, 24, 32) for a in np.arange(8) * np.pi / 4]
SHIFTS = [(0, 0)] + RING
RMAX = 32
BITS, TAB = 5, 32
BAND = 40


_TABS = {}


def _tab(dev):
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
        assert (t.sum(1) == 32768).all()
        _TABS[k] = torch.from_numpy(t).to(dev)
    return _TABS[k]


def _inverse(H):
    return cv2.invert(np.asarray(H, np.float64).reshape(3, 3), flags=cv2.DECOMP_LU)[1]


def _coords(Mi, Hh, Ww, nearest, dev):
    bh0 = min(16, Hh)
    bw0 = min(1024 // bh0, Ww)
    x = torch.arange(Ww, dtype=torch.float64, device=dev)[None, :]
    y = torch.arange(Hh, dtype=torch.float64, device=dev)[:, None]
    xb = torch.div(x, bw0, rounding_mode="floor") * bw0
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
    return torch.round(fX).to(torch.int64), torch.round(fY).to(torch.int64)


_MODE = {}


def _fma(a, b, c):
    return (a.double() * b.double() + c.double()).float()


def _coords_f32(Mi, Hh, Ww, dev):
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
            t = _tab(dev)[ph]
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
    return torch.floor(v + 0.5).clamp(0, 255).to(torch.uint8) if q.dtype == torch.uint8 else v.to(q.dtype)


def _detect_mode():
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
    q = torch.as_tensor(q).to(dev)
    Mi = [float(v) for v in _inverse(H).reshape(-1)]
    return _warp_linear_mode(q, Mi, Hh, Ww, dev, mode or _detect_mode())


def warp_nearest_mask(posq, H, Hh, Ww, dev):
    Mi = [float(v) for v in _inverse(H).reshape(-1)]
    X, Y = _coords(Mi, Hh, Ww, True, dev)
    hq, wq = posq.shape
    X = X.clamp(-32768, 32767)
    Y = Y.clamp(-32768, 32767)
    ins = (X >= 0) & (X < wq) & (Y >= 0) & (Y < hq)
    idx = Y.clamp(0, hq - 1) * wq + X.clamp(0, wq - 1)
    return posq.reshape(-1)[idx] & ins


def _cfog(img):
    import coarse.rankers.cfog as CF
    import cuda_ops
    if cuda_ops.ops(img.device) is not None:
        return CF.cfog_fused(img.float())
    return CF.cfog(img.float())


def _erode5(m):
    x = 1.0 - m.float()[None, None]
    return F.max_pool2d(x, 5, 1, 2)[0, 0] == 0


def _ncc_torch(Fq, Fc, M, chunk):
    c9, h, w = Fq.shape
    Fcp = F.pad(Fc, (RMAX,) * 4)
    Vp = F.pad(torch.ones(h, w, device=Fc.device), (RMAX,) * 4)
    Mf = M.float()
    vals, cnts = [], []
    for s0 in range(0, len(SHIFTS), chunk):
        sh = SHIFTS[s0:s0 + chunk]
        Fcs = torch.stack([Fcp[:, RMAX + dy:RMAX + dy + h, RMAX + dx:RMAX + dx + w] for dx, dy in sh])
        mp = (torch.stack([Vp[RMAX + dy:RMAX + dy + h, RMAX + dx:RMAX + dx + w] for dx, dy in sh]) * Mf[None])[:, None]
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
    v = np.where(cnts < 200, np.nan, vals.astype(np.float64))
    s0, ring = v[0], v[1:]
    ring = ring[np.isfinite(ring)]
    if len(ring) < 4 or not np.isfinite(s0) or ring.std() <= 0:
        return float("nan")
    return float((s0 - ring.mean()) / ring.std())


def verify_z_v2(q, gray, H, dev, chunk=5):
    grays, Hs = [gray], [H]
    dev = torch.device(dev)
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
    S = torch.stack(st).cpu().numpy()
    out = [float("nan")] * n
    live = []
    for i in range(n):
        if S[i, 0] < 500:
            continue
        Hh, Ww = work[i][3], work[i][4]
        y0, y1, x0, x1 = max(0, S[i, 1] - BAND), min(Hh, S[i, 2] + BAND + 1), max(0, S[i, 3] - BAND), min(Ww, S[i, 4] + BAND + 1)
        gt, qw, m0 = work[i][0], work[i][1], work[i][2]
        Fq, Fc = _cfog(qw[y0:y1, x0:x1]), _cfog(gt[y0:y1, x0:x1])
        M = _erode5(m0[y0:y1, x0:x1])
        live.append((i, Fq.contiguous(), Fc.contiguous(), M))
    if not live:
        return out[0]
    import cuda_ops.v2_verifyz as VK
    K = VK.ops(dev)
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
        vals, cnts = o.mean(2).cpu().numpy(), c.cpu().numpy()
    else:
        res = [_ncc_torch(Fq, Fc, M, chunk) for _, Fq, Fc, M in live]
        vals = torch.stack([r[0] for r in res]).cpu().numpy()
        cnts = torch.stack([r[1] for r in res]).cpu().numpy()
    for k, (i, *_r) in enumerate(live):
        out[i] = _finish(vals[k], cnts[k])
    return out[0]
