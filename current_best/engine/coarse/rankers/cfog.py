import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import cuda_ops
from coarse.common import HIT_M, PRIOR_M
from coarse.photo import canvas_of, load_frame
from coarse.rankers.dino_tokens import peak_coordinates, peaks

LADDER = (2.0, 4.0, 8.0, 16.0, 32.0)
BINS, SIGMA = 9, 1.0
STRUCT_BINS = 8
CELL = 14
N_OUT = 20
TILE = 1024


def band_of(gsd):
    fine = next((g for g in LADDER if g >= gsd), LADDER[-1])
    return fine, 2 * fine


def _conv(x, k):
    kh, kw = k.shape
    return F.conv2d(F.pad(x[None, None], (kw // 2, kw // 2, kh // 2, kh // 2), mode="reflect"), k[None, None])[0, 0]


def cfog(gray):
    g, dev = gray.float(), gray.device
    sobel = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=dev)
    gx, gy = _conv(g, sobel), _conv(g, sobel.T.contiguous())
    r = int(round(SIGMA * 4))
    k = torch.exp(-(torch.arange(-r, r + 1, device=dev).float() ** 2) / (2 * SIGMA ** 2))
    k = k / k.sum()
    f = torch.empty((BINS,) + g.shape, device=dev)
    for c in range(BINS):
        t = math.pi * c / BINS
        f[c] = _conv(_conv((gx * math.cos(t) + gy * math.sin(t)).abs(), k[None]), k[:, None])
    del gx, gy
    prev, first = f[-1].clone(), f[0].clone()
    for c in range(BINS):
        cur = f[c].clone()
        f[c] = (prev + cur + (f[c + 1] if c + 1 < BINS else first)) / 3
        prev = cur
    n = torch.zeros_like(g)
    for c in range(BINS):
        n += f[c] ** 2
    f /= n.sqrt_() + 1e-6
    return f


def structural(gray):
    g, dev = gray.float(), gray.device
    sobel = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=dev)
    gx, gy = _conv(g, sobel), _conv(g, sobel.T.contiguous())
    mag, ang = torch.hypot(gx, gy), torch.remainder(torch.atan2(gy, gx), math.pi)
    del gx, gy
    k = torch.tensor([0.25, 0.5, 0.25], device=dev)
    f = torch.empty((STRUCT_BINS,) + g.shape, device=dev)
    for b in range(STRUCT_BINS):
        x = _conv(_conv(mag * torch.cos(2 * (ang - math.pi * b / STRUCT_BINS)).clamp_min(0), k[None]), k[:, None])
        f[b] = (x - x.mean()) / (x.std(unbiased=False) + 1e-6)
    return f


def _gauss(dev):
    r = int(round(SIGMA * 4))
    k = torch.exp(-(torch.arange(-r, r + 1, device=dev).float() ** 2) / (2 * SIGMA ** 2))
    return k / k.sum()


_PRM = {}


def _prm(kind, dev):
    key = (kind, str(dev))
    if key not in _PRM:
        if kind == "trig":
            t = [math.pi * c / BINS for c in range(BINS)]
            v = [math.cos(a) for a in t] + [math.sin(a) for a in t]
        else:
            v = [math.pi * b / STRUCT_BINS for b in range(STRUCT_BINS)] + [0.25, 0.5, 0.25, math.pi]
        _PRM[key] = torch.tensor(v, dtype=torch.float32, device=dev)
    return _PRM[key]


def cfog_fused(gray, with_sq=False):
    K = cuda_ops.ops(gray.device)
    g = gray.float().contiguous()
    f = torch.empty((BINS,) + tuple(g.shape), device=g.device)
    sq = torch.empty(tuple(g.shape), device=g.device) if with_sq else None
    K.cfog(g, f, sq, torch.cat([_prm("trig", g.device), _gauss(g.device)]))
    return (f, sq) if with_sq else f


def structural_fused(gray):
    K = cuda_ops.ops(gray.device)
    g = gray.float().contiguous()
    f = torch.empty((STRUCT_BINS,) + tuple(g.shape), device=g.device)
    K.structural(g, f, _prm("struct", g.device))
    for b in range(STRUCT_BINS):
        x = f[b]
        f[b] = (x - x.mean()) / (x.std(unbiased=False) + 1e-6)
    return f


def masked_ncc_fused(Fm, Fsq, shape, q, mask, H0, W0):
    K = cuda_ops.ops(Fm.device)
    H, W = shape
    n = mask.sum()
    qz = (q - (q * mask).sum((1, 2), keepdim=True) / n) * mask
    Fmask = torch.fft.rfft2(mask, s=(H, W)).contiguous()
    Fsq = Fsq.contiguous()
    acc = torch.zeros(Fm.shape[1:], dtype=Fm.dtype, device=Fm.device)
    for c in range(len(Fm)):
        K.cmul_conj(acc, Fm[c].contiguous(), torch.fft.rfft2(qz[c], s=(H, W)).contiguous(), accumulate=True)
    num = torch.fft.irfft2(acc, s=(H, W)).contiguous()
    P = acc
    K.cmul_conj(P, Fsq, Fmask)
    var_m = torch.fft.irfft2(P, s=(H, W)).contiguous()
    nf = float(n)
    for c in range(len(Fm)):
        K.cmul_conj(P, Fm[c].contiguous(), Fmask)
        K.sub_sq_div(var_m, torch.fft.irfft2(P, s=(H, W)).contiguous(), nf)
    h, w = mask.shape
    out = torch.empty((H0 - h + 1, W0 - w + 1), device=Fm.device)
    K.ncc_finish(out, num, var_m, float((qz ** 2).sum()))
    return out


def masked_ncc(Fm, Fsq, shape, q, mask, H0, W0):
    H, W = shape
    n = mask.sum()
    qz = (q - (q * mask).sum((1, 2), keepdim=True) / n) * mask
    Fk = torch.conj(torch.fft.rfft2(mask, s=(H, W)))
    acc = torch.zeros_like(Fm[0])
    for c in range(len(Fm)):
        acc += Fm[c] * torch.conj(torch.fft.rfft2(qz[c], s=(H, W)))
    num = torch.fft.irfft2(acc, s=(H, W))
    del acc
    var_m = torch.fft.irfft2(Fsq * Fk, s=(H, W))
    for c in range(len(Fm)):
        var_m -= torch.fft.irfft2(Fm[c] * Fk, s=(H, W)) ** 2 / n
    out = num / torch.sqrt(var_m.clamp_min(1e-6) * (qz ** 2).sum())
    h, w = mask.shape
    return out[:H0 - h + 1, :W0 - w + 1]


def map_fft(f, sq=None):
    s = (cv2.getOptimalDFTSize(f.shape[1]), cv2.getOptimalDFTSize(f.shape[2]))
    Fm = torch.empty((f.shape[0], s[0], s[1] // 2 + 1), dtype=torch.complex64, device=f.device)
    own = sq is None
    if own:
        sq = torch.zeros(f.shape[1:], dtype=f.dtype, device=f.device)
    for c in range(f.shape[0]):
        Fm[c] = torch.fft.rfft2(f[c], s=s)
        if own:
            sq += f[c] ** 2
    return Fm, torch.fft.rfft2(sq, s=s), s


FUSED = {cfog: lambda g, with_sq: cfog_fused(g, True) if with_sq else (cfog_fused(g), None),
         structural: lambda g, with_sq: (structural_fused(g), None)}


class Cfog:
    def __init__(self, dev, fused=False):
        self.dev = dev
        self.fused = bool(fused) and cuda_ops.ops(dev) is not None

    @staticmethod
    def write(d, scene, gsd, log):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        b = scene.b
        H, W = int(math.ceil((b.top - b.bottom) / gsd)), int(math.ceil((b.right - b.left) / gsd))
        out = np.lib.format.open_memmap(d / f"pan_{gsd:g}.npy", mode="w+", dtype=np.uint8, shape=(H, W))
        for r in range(0, H, TILE):
            for c in range(0, W, TILE):
                a, _ = scene.window(b.left + c * gsd, b.top - r * gsd, TILE, gsd)
                out[r:r + TILE, c:c + TILE] = a[0, :min(TILE, H - r), :min(TILE, W - c)]
        out.flush()
        json.dump(dict(x0=b.left, y0=b.top, gsd=gsd), open(d / f"pan_{gsd:g}.json", "w"))
        log(f"cfog map copy {gsd:g} m/px: {H} x {W}")

    @staticmethod
    def crop(d, gsd, x, y, n):
        d = Path(d)
        m = json.load(open(d / f"pan_{gsd:g}.json"))
        a = np.load(d / f"pan_{gsd:g}.npy", mmap_mode="r")
        r0, c0 = int(round((m["y0"] - y) / gsd)), int(round((x - m["x0"]) / gsd))
        out = np.zeros((n, n), np.uint8)
        r1, c1 = max(r0, 0), max(c0, 0)
        r2, c2 = min(r0 + n, a.shape[0]), min(c0 + n, a.shape[1])
        if r2 > r1 and c2 > c1:
            out[r1 - r0:r2 - r0, c1 - c0:c2 - c0] = a[r1:r2, c1:c2]
        return out, m["x0"] + c0 * gsd, m["y0"] - r0 * gsd

    def _prepare(self, f, img, north, folder, gsd, px, py):
        canvas, mask = canvas_of(f, img, north, gsd, CELL)
        mask = cv2.erode((mask > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        half = PRIOR_M + canvas.shape[0] * gsd / 2
        n = int(math.ceil(2 * half / gsd))
        crop, wx0, wy0 = self.crop(folder, gsd, px - half, py + half, n)
        return canvas, mask, crop, wx0, wy0

    def one(self, f, img, north, folder, gsd, px, py, feat=cfog):
        prepared = self._prepare(f, img, north, folder, gsd, px, py)
        return self._rank(prepared, feat, gsd, px, py)

    def _rank(self, prepared, feat, gsd, px, py):
        dev = self.dev
        canvas, mask, crop, wx0, wy0 = prepared
        hq, wq = canvas.shape
        n = crop.shape[0]
        fused = self.fused and feat in FUSED
        if fused:
            fm, sq = FUSED[feat](torch.from_numpy(crop).to(dev), True)
            Fm, Fsq, shape = map_fft(fm, sq)
            del fm, sq
            ncc = masked_ncc_fused(Fm, Fsq, shape, FUSED[feat](torch.from_numpy(canvas).to(dev), False)[0], torch.from_numpy(mask).to(dev), n, n)
        else:
            fm = feat(torch.from_numpy(crop).to(dev))
            Fm, Fsq, shape = map_fft(fm)
            del fm
            ncc = masked_ncc(Fm, Fsq, shape, feat(torch.from_numpy(canvas).to(dev)), torch.from_numpy(mask).to(dev), n, n)
        del Fm, Fsq
        xs = wx0 + (wq / 2 + torch.arange(ncc.shape[1], device=dev)) * gsd
        ys = wy0 - (hq / 2 + torch.arange(ncc.shape[0], device=dev)) * gsd
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        allow = torch.hypot(xx - px, yy - py) <= PRIOR_M
        if int(allow.sum()) < 2:
            return [], -1e9
        ix, iy, v = peaks(ncc, allow, max(1, int(HIT_M / gsd)), N_OUT)
        z = float((v[0] - ncc[allow].mean()) / ncc[allow].std().clamp(min=1e-9))
        return peak_coordinates(xx, yy, ix, iy), z

    def locate(self, f, scene, folder, px, py):
        img = load_frame(f["path"], f["cam"])
        north = scene.north_az(float(f["lat"]), float(f["lon"]))
        out = {}
        fine, coarse = band_of(f["gsd"])
        prepared_fine = self._prepare(f, img, north, folder, fine, px, py)
        for name, gsd, feat in (("cfog_fine", fine, cfog), ("cfog_coarse", coarse, cfog), ("struct", fine, structural)):
            if gsd == fine:
                out[name] = self._rank(prepared_fine, feat, gsd, px, py)
            else:
                out[name] = self.one(f, img, north, folder, gsd, px, py, feat)
            if self.dev == "cuda":
                torch.cuda.empty_cache()
        return out
