import torch
import torch.nn.functional as F

from cuda_ops import v2_cfogncc as V2

TILES = (512, 1024, 2048)
ZERO_BLOCK = 64


def choose_tile(h, w, tiles=TILES):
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


def _tile_lists(sq, org, T):
    H, W = sq.shape
    g = ZERO_BLOCK
    occ = F.max_pool2d((sq > 0).float()[None, None], g, g, ceil_mode=True)[0, 0].cpu()
    zero = [False] * len(org)
    for i, (r, c) in enumerate(org):
        if r >= H or c >= W:
            continue
        r1, c1 = min(r + T, H), min(c + T, W)
        zero[i] = not bool(occ[r // g:(r1 - 1) // g + 1, c // g:(c1 - 1) // g + 1].any())
    return [o for o, z in zip(org, zero) if not z]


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


def _prod_ref(Ft, Fq, Fk):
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
    Ho, Wo = out.shape
    var = vb[:, 0].clone()
    for c in range(vb.shape[1] - 1):
        var -= vb[:, 1 + c] ** 2 / nf
    nv = num * nscale if nscale != 1.0 else num
    res = nv / torch.sqrt(var.clamp_min(1e-6) * qsum)
    for b, (r, c) in enumerate(org):
        bh, bw = min(Bh, Ho - r), min(Bw, Wo - c)
        out[r:r + bh, c:c + bw] = res[b, :bh, :bw]


def masked_ncc_tiled(fm, sq, q, mask, Ho, Wo, max_mb=384):
    dev = fm.device
    C, H, W = fm.shape
    h, w = mask.shape
    fm = fm.contiguous()
    sq = sq.contiguous()
    T = choose_tile(h, w)
    Bh, Bw = _geometry(h, w, T)
    assert Ho <= H - h + 1 and Wo <= W - w + 1, "output larger than the valid correlation range"
    K = V2.ops(dev)
    nb, _ = _auto_batch(T, C, max_mb)
    kept = _tile_lists(sq, _origins(Ho, Wo, Bh, Bw), T)
    out = torch.zeros((Ho, Wo), dtype=torch.float32, device=dev)
    if not kept:
        return out
    n = mask.sum()
    qz = (q - (q * mask).sum((1, 2), keepdim=True) / n) * mask
    qsum = float((qz ** 2).sum())
    nf = float(n)
    Fk = torch.fft.rfft2(mask, s=(T, T)).contiguous()
    Fq = torch.fft.rfft2(qz, s=(T, T)).contiguous()
    org_t = torch.tensor(kept, dtype=torch.int32, device=dev)
    for i in range(0, len(kept), nb):
        org_c, orgt_c = kept[i:i + nb], org_t[i:i + nb]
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
            K.finish(out, real, (C + 2) * T * T, real.view(-1)[T * T:], (C + 2) * T * T, orgt_c, 1.0, nf, qsum, C, T, Bh, Bw)
        else:
            _finish_ref(out, real[:, 0], real[:, 1:], org_c, 1.0, nf, qsum, Bh, Bw)
    return out
