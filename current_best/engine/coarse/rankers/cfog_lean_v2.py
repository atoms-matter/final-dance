import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import cuda_ops
from coarse.photo import canvas_of, load_frame
from coarse.rankers import cfog as CF
from cuda_ops import v2_cfoglean as VL


def cfog_basis(dev):
    c = np.arange(9)
    rows = [np.ones(9) / 3]
    for k in (1, 2, 4):
        rows += [np.cos(2 * np.pi * k * c / 9) * math.sqrt(2 / 9), np.sin(2 * np.pi * k * c / 9) * math.sqrt(2 / 9)]
    return torch.tensor(np.stack(rows), dtype=torch.float32, device=dev)


def struct_basis(sd):
    b = np.arange(8)
    cols = [np.ones(8) / math.sqrt(8)]
    for k in (1, 2):
        cols += [np.cos(2 * np.pi * k * b / 8) * math.sqrt(2 / 8), np.sin(2 * np.pi * k * b / 8) * math.sqrt(2 / 8)]
    cols += [(-1.0) ** b / math.sqrt(8)]
    Bt = np.stack(cols, 1)
    D = np.diag(1.0 / (np.asarray(sd, np.float64) + 1e-6))
    E, _ = np.linalg.qr(D @ Bt)
    return E, E.T @ D


class CfogLean:
    def __init__(self, dev, fused=True):
        self.dev = dev
        self.fused = bool(fused) and cuda_ops.ops(dev) is not None

    def locate(self, f, scene, folder, px, py):
        self._cache = {}
        img = load_frame(f["path"], f["cam"])
        north = scene.north_az(float(f["lat"]), float(f["lon"]))
        out = {}
        fine, coarse = CF.band_of(f["gsd"])
        for name, gsd, feat in (("cfog_fine", fine, CF.cfog), ("cfog_coarse", coarse, CF.cfog), ("struct", fine, CF.structural)):
            out[name] = self._one_lean(f, img, north, folder, gsd, px, py, feat)
        self._cache = {}
        return out

    def _prep(self, f, img, north, folder, gsd, px, py):
        c = self._cache.get(gsd)
        if c is not None:
            return c
        dev = self.dev
        canvas, mask = canvas_of(f, img, north, gsd, CF.CELL)
        mask = cv2.erode((mask > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        hq, wq = canvas.shape
        half = CF.PRIOR_M + hq * gsd / 2
        n = int(math.ceil(2 * half / gsd))
        crop, wx0, wy0 = CF.Cfog.crop(folder, gsd, px - half, py + half, n)
        c = dict(crop=torch.from_numpy(crop).to(dev), canvas=torch.from_numpy(canvas).to(dev), mask=torch.from_numpy(mask).to(dev),
                 hq=hq, wq=wq, n=n, wx0=wx0, wy0=wy0, allow=None)
        self._cache[gsd] = c
        return c

    def _allow(self, c, gsd, px, py):
        if c["allow"] is None:
            dev, n, hq, wq = self.dev, c["n"], c["hq"], c["wq"]
            Ho, Wo = n - hq + 1, n - wq + 1
            xs = c["wx0"] + (wq / 2 + torch.arange(Wo, device=dev)) * gsd
            ys = c["wy0"] - (hq / 2 + torch.arange(Ho, device=dev)) * gsd
            allow = torch.hypot((xs - px)[None, :], (ys - py)[:, None]) <= CF.PRIOR_M
            c["allow"] = (allow, xs.cpu().numpy(), ys.cpu().numpy())
        return c["allow"]

    def _one_lean(self, f, img, north, folder, gsd, px, py, feat):
        dev = self.dev
        c = self._prep(f, img, north, folder, gsd, px, py)
        n, mask = c["n"], c["mask"]
        fused = self.fused
        is_struct = feat is CF.structural
        Eproj = None
        if fused and is_struct:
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
        fm, qz, sq = self._project(fm, qz, sq, is_struct, Eproj)
        s = cv2.getOptimalDFTSize(n)
        ncc = self._ncc(fm, sq, qz, mask, qsum, nf, n, s)
        del fm, sq
        allow, xs, ys = self._allow(c, gsd, px, py)
        return self._post(ncc, allow, xs, ys, CF.nms_cells(gsd))     # audit 5 Dec: cfg nms_round (was the floor of 128 m / gsd)

    def _struct_map_rank(self, crop):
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
        if E is not None:
            return fm, torch.mm(E.T, qz.reshape(8, -1)).view(6, *qz.shape[1:]), sq
        if not is_struct:
            U = cfog_basis(dev)
            g = torch.mm(U, fm.view(C, -1)).view(7, H, W)
            sq = torch.zeros((H, W), dtype=g.dtype, device=dev)
            for k in range(7):
                sq += g[k] ** 2
            return g, torch.mm(U, qz.reshape(C, -1)).view(7, *qz.shape[1:]), sq
        Gm = torch.empty((C, C), dtype=torch.float64)
        for i in range(C):
            for j in range(i, C):
                Gm[i, j] = Gm[j, i] = (fm[i] * fm[j]).sum(dtype=torch.float64)
        V = np.linalg.eigh(Gm.numpy())[1][:, -6:]
        E = torch.tensor(V, dtype=torch.float32, device=dev)
        return torch.mm(E.T, fm.view(C, -1)).view(6, H, W), torch.mm(E.T, qz.reshape(C, -1)).view(6, *qz.shape[1:]), sq

    def _ncc(self, fm, sq, qz, mask, qsum, nf, n, s):
        dev = fm.device
        K = cuda_ops.ops(dev) if self.fused else None
        KL = VL.ops(dev) if K is not None else None
        C = len(fm)
        h, w = mask.shape
        Ho, Wo = n - h + 1, n - w + 1
        half = s // 2 + 1
        if n >= 4096 and max(h, w) <= 160:
            from coarse.rankers import cfog_ncc_v2 as NV2
            out = NV2.masked_ncc_tiled(fm, sq, qz, mask, Ho, Wo)
            qp = float((qz ** 2).sum())
            if qp != qsum:
                out = out * math.sqrt(qp / qsum)
            return out
        Fm = torch.empty((C, s, half), dtype=torch.complex64, device=dev)
        for k in range(C):
            Fm[k] = torch.fft.rfft2(fm[k], s=(s, s))
        Fsq = torch.fft.rfft2(sq, s=(s, s)).contiguous()
        pr = lambda x: torch.fft.fft(torch.fft.rfft(x, n=s, dim=-1), n=s, dim=-2).contiguous()
        Fmask = pr(mask)
        acc = torch.zeros((s, half), dtype=torch.complex64, device=dev)
        g = 4
        for c0 in range(0, C, g):
            Q = torch.stack([pr(qz[k]) for k in range(c0, min(c0 + g, C))])
            if KL is not None:
                KL.cmul_sum(acc, Fm[c0:c0 + len(Q)], Q, accumulate=c0 > 0)
            elif K is not None:
                for j in range(len(Q)):
                    K.cmul_conj(acc, Fm[c0 + j], Q[j], accumulate=True)
            else:
                for j in range(len(Q)):
                    acc += Fm[c0 + j] * torch.conj(Q[j])
            del Q
        num = torch.fft.irfft2(acc, s=(s, s)).contiguous()
        P = acc
        if K is not None:
            K.cmul_conj(P, Fsq, Fmask)
        else:
            P = Fsq * torch.conj(Fmask)
        var = torch.fft.irfft2(P, s=(s, s)).contiguous()
        if KL is not None:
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

    def _post(self, ncc, allow, xs, ys, nms):
        dev = ncc.device
        H, W = ncc.shape
        NEG = -1e9
        Z = torch.where(allow, ncc, torch.zeros((), device=dev))
        st = torch.stack([allow.sum(dtype=torch.float64), Z.sum(dtype=torch.float64), (Z * Z).sum(dtype=torch.float64)])
        Z.masked_fill_(~allow, NEG)
        b = nms + 1
        bm, bi = F.max_pool2d(Z[None, None], b, b, ceil_mode=True, return_indices=True)
        bm, bi = bm[0, 0], bi[0, 0]
        st_h = st.cpu().numpy()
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
