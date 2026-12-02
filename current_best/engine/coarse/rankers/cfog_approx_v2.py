"""RESULT-CHANGING speedups of the CFOG / structural ranker (speed_v2, package cfogapprox). Nothing here is wired into the pipeline; every version is picked by a string.

  impl="orig"           Cfog.locate unchanged (baseline).
  impl="ssd"            CFOG's own published matching: masked cosine similarity of the descriptors (no mean removal). 22 full FFTs instead of 31.
  impl="ssd_zm"         As ssd, but the query's per-channel mean is removed (numerator = the original NCC's) and the map's mean term is replaced by
                        the channel-summed mean. 23 FFTs. Math in score_ssd().
  impl="cascade"        Coarse-to-fine: the coarse-scale CFOG map (computed anyway) gives the top-K peaks; the fine-scale CFOG and structural NCC is
                        then evaluated EXACTLY, but only in a (2r+1)^2 window of offsets around each peak, by batched small FFTs on map regions.
  impl="cascade_shared" cascade, with the cfog_fine and struct windows sharing one crop read, one canvas build and one region extraction.

Self-contained: uses only cfog.py's cfog / structural / map_fft / masked_ncc / band_of and plain torch FFTs. Lower-level scorers take crop features, canvas
features and a mask (no scene, no map file), so they can be tested on synthetic data: score_orig, score_ssd, search_full, fine_windows, cascade_core.

z for the cascade (only windows are scored, so the original "peak vs the whole allowed map" z does not exist): see cascade_core(). The fusion (coarse/fusion.py)
uses only the rank lists, so z only matters for the pipeline's logging / confidence features.
"""
import math
from contextlib import contextmanager

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from coarse.common import HIT_M, PRIOR_M
from coarse.photo import canvas_of, load_frame
from coarse.rankers.cfog import BINS, CELL, FUSED, N_OUT, SIGMA, STRUCT_BINS, band_of, cfog, map_fft, masked_ncc, structural
from coarse.rankers.dino_tokens import peaks

VERSIONS = {
    "orig": ("exact", "Cfog.locate unchanged: zero-mean NCC, 31 full-size FFTs per CFOG scale (28 structural)."),
    "ssd": ("changes", "masked cosine similarity of the descriptors (published CFOG matching, no mean removal): 22 FFTs per CFOG scale; structural keeps the baseline."),
    "ssd_zm": ("changes", "ssd with the query's channel means removed and the map mean term approximated by the channel-summed mean: 23 FFTs per CFOG scale."),
    "cascade": ("changes", "coarse CFOG top-K peaks, then exact fine CFOG and structural NCC only in +-r pixel windows around them (batched small FFTs)."),
    "cascade_shared": ("changes", "cascade with one fine crop read / canvas build / region extraction shared by cfog_fine and struct."),
}
M_FEAT = 5      # margin (px) around a region so that its features equal the full crop's: Sobel 1 + Gaussian 4


# ------------------------------------------------------------------------------------------------------------------ FFT counting

@contextmanager
def count_ffts():
    """Counts torch.fft.rfft2 / irfft2 calls (and output elements) made inside the block: `with count_ffts() as c: ...; c["n"], c["elems"]`."""
    c = {"n": 0, "elems": 0}
    r, i = torch.fft.rfft2, torch.fft.irfft2

    def wrap(fn):
        def inner(x, *a, **k):
            y = fn(x, *a, **k)
            c["n"] += 1
            c["elems"] += y.numel()
            return y
        return inner
    torch.fft.rfft2, torch.fft.irfft2 = wrap(r), wrap(i)
    try:
        yield c
    finally:
        torch.fft.rfft2, torch.fft.irfft2 = r, i


# ------------------------------------------------------------------------------------------------------------------ full-map scorers

def score_orig(fm, q, mask):
    """The baseline masked NCC. fm (C, H, W) crop features, q (C, h, w) canvas features, mask (h, w). -> (H - h + 1, W - w + 1)."""
    Fm, Fsq, shape = map_fft(fm)
    return masked_ncc(Fm, Fsq, shape, q, mask, fm.shape[1], fm.shape[2])


def score_ssd(fm, q, mask, zm=False):
    """Masked descriptor similarity at every offset. fm (C, H, W), q (C, h, w), mask (h, w). -> (H - h + 1, W - w + 1).

    zm=False ("ssd"): the cosine similarity of the masked query and the map under the mask, all channels together, no mean removal:
        S(i,j) = sum_c sum_p mask(p) m_c(i+p) q_c(p) / sqrt( sum_p mask(p) sum_c m_c(i+p)^2  *  sum_c sum_p mask(p) q_c(p)^2 ).
    This is the SSD of Ye et al. up to the normalisation: |m - q|^2 = |m|^2 + |q|^2 - 2<m,q>, and CFOG's per-pixel L2 normalisation makes sum_c m_c^2 ~ 1
    wherever there is any gradient, so the cosine ranks like the SSD while staying in [-1, 1]. FFTs: C map + 1 (sum of squares) + 1 mask + C query
    + 1 numerator inverse + 1 denominator inverse = 2C + 4 (22 for 9 channels). No per-channel mean terms, hence no C inverse FFTs.
    Meant for CFOG (non-negative channels); it is not applied to structural, whose zero-mean channels make a plain cosine meaningless.

    zm=True ("ssd_zm"): query channels get their own masked mean removed (qz_c = mask (q_c - mean_c), exactly as the baseline), so
        num(i,j) = sum_c sum_p qz_c(p) m_c(i+p)  (the baseline's numerator: sum_p qz_c(p) = 0 makes any map mean drop out of it),
    and the baseline's map variance  var = S(sum_c m_c^2) - sum_c S(m_c)^2 / n  (S = masked window sum, n = mask area) needs C inverse FFTs, one per channel.
    It is replaced by  var ~= S(sum_c m_c^2) - S(sum_c m_c)^2 / (C n):  sum_c a_c^2 >= (sum_c a_c)^2 / C (Cauchy-Schwarz), with equality when every
    channel has the same window mean, so the approximation SUBTRACTS LESS and overestimates the variance (scores biased low where channel means differ,
    e.g. a window dominated by one edge direction). sum_c m_c needs no new FFT (the spectrum is linear: Fm.sum(0)), only one inverse. FFTs: 2C + 5 (23)."""
    H, W = fm.shape[1:]
    s = (cv2.getOptimalDFTSize(H), cv2.getOptimalDFTSize(W))
    Fm = torch.stack([torch.fft.rfft2(fm[c], s=s) for c in range(len(fm))])
    Fsq = torch.fft.rfft2((fm ** 2).sum(0), s=s)
    n = mask.sum()
    qm = (q - (q * mask).sum((1, 2), keepdim=True) / n) * mask if zm else q * mask
    Fk = torch.conj(torch.fft.rfft2(mask, s=s))
    acc = torch.zeros_like(Fm[0])
    for c in range(len(Fm)):
        acc += Fm[c] * torch.conj(torch.fft.rfft2(qm[c], s=s))
    num = torch.fft.irfft2(acc, s=s)
    var = torch.fft.irfft2(Fsq * Fk, s=s)
    if zm:
        var = var - torch.fft.irfft2(Fm.sum(0) * Fk, s=s) ** 2 / (len(fm) * n)
    out = num / torch.sqrt(var.clamp_min(1e-6) * (qm ** 2).sum())
    h, w = mask.shape
    return out[:H - h + 1, :W - w + 1]


def search_full(fm, q, mask, allow, nms, k=N_OUT, impl="orig"):
    """Full-map search with one of the full-map scorers. allow: bool (H - h + 1, W - w + 1). -> (ij (m, 2) long, values, z, ncc)."""
    ncc = score_orig(fm, q, mask) if impl == "orig" else score_ssd(fm, q, mask, zm=(impl == "ssd_zm"))
    if int(allow.sum()) < 2:
        return torch.zeros(0, 2, dtype=torch.long), torch.zeros(0), -1e9, ncc
    ix, iy, v = peaks(ncc, allow, nms, k)
    z = float((v[0] - ncc[allow].mean()) / ncc[allow].std().clamp(min=1e-9))
    return torch.stack([iy, ix], 1), v, z, ncc


# ------------------------------------------------------------------------------------------------------------------ batched features

def _conv_b(x, k):
    kh, kw = k.shape
    return F.conv2d(F.pad(x[:, None], (kw // 2, kw // 2, kh // 2, kh // 2), mode="reflect"), k[None, None])[:, 0]


def _sobel(g):
    s = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=g.device)
    return _conv_b(g, s), _conv_b(g, s.T.contiguous())


def cfog_batch(g):
    """(B, H, W) -> (B, 9, H, W): cfog() on every image of the batch (same arithmetic up to summation order)."""
    g = g.float()
    gx, gy = _sobel(g)
    r = int(round(SIGMA * 4))
    k = torch.exp(-(torch.arange(-r, r + 1, device=g.device).float() ** 2) / (2 * SIGMA ** 2))
    k = k / k.sum()
    f = torch.stack([_conv_b(_conv_b((gx * math.cos(math.pi * c / BINS) + gy * math.sin(math.pi * c / BINS)).abs(), k[None]), k[:, None])
                     for c in range(BINS)], 1)
    f = (torch.roll(f, 1, 1) + f + torch.roll(f, -1, 1)) / 3
    return f / ((f ** 2).sum(1, keepdim=True).sqrt() + 1e-6)


def struct_raw_batch(g):
    """(B, H, W) -> (B, 8, H, W): structural() channels before the per-channel standardisation."""
    g = g.float()
    gx, gy = _sobel(g)
    mag, ang = torch.hypot(gx, gy), torch.remainder(torch.atan2(gy, gx), math.pi)
    k = torch.tensor([0.25, 0.5, 0.25], device=g.device)
    return torch.stack([_conv_b(_conv_b(mag * torch.cos(2 * (ang - math.pi * b / STRUCT_BINS)).clamp_min(0), k[None]), k[:, None])
                        for b in range(STRUCT_BINS)], 1)


def struct_batch(g, mu, sd):
    """structural() with the standardisation taken from (mu, sd) (8,) instead of from the image itself."""
    return (struct_raw_batch(g) - mu[None, :, None, None]) / (sd[None, :, None, None] + 1e-6)


class _Moments:
    def __init__(self):
        self.n, self.s, self.s2 = 0, 0.0, 0.0

    def add(self, x):       # (B, 8, h, w)
        x = x.double()
        self.n += x.shape[0] * x.shape[2] * x.shape[3]
        self.s = self.s + x.sum((0, 2, 3))
        self.s2 = self.s2 + (x ** 2).sum((0, 2, 3))

    def get(self):
        mu = self.s / self.n
        return mu.float(), (self.s2 / self.n - mu ** 2).clamp_min(0).sqrt().float()


def struct_stats(crop, mode="tiles", tile=192, ntiles=16, seed=0):
    """Per-channel (mean, spread) of structural() over the crop, which structural() uses to standardise the map channels.
    exact: the whole crop in row bands (same numbers as structural()); tiles: ntiles random tile x tile pieces (an estimate; a wrong mean or spread rescales
    a channel's weight in the NCC). The "pool" mode (statistics of the windows' own regions) is handled in fine_windows."""
    H, W = crop.shape
    mom, m = _Moments(), M_FEAT
    if mode == "exact" or H < tile + 2 * m or W < tile + 2 * m:
        for r0 in range(0, H, 512):
            a, b = max(r0 - m, 0), min(r0 + 512 + m, H)
            mom.add(struct_raw_batch(crop[a:b][None].float())[:, :, r0 - a:min(r0 + 512, H) - a])
    else:
        rng = np.random.default_rng(seed)
        for _ in range(ntiles):
            i, j = int(rng.integers(m, H - tile - m + 1)), int(rng.integers(m, W - tile - m + 1))
            mom.add(struct_raw_batch(crop[i - m:i + tile + m, j - m:j + tile + m][None].float())[:, :, m:-m, m:-m])
    return mom.get()


# ------------------------------------------------------------------------------------------------------------------ window scoring

def _regions(crop, cc, r, h, w, m):
    """(B, h + 2r + 2m, w + 2r + 2m) float: the crop around each top-left offset (i0, j0) in cc, zero outside the crop."""
    H, W = crop.shape
    out = torch.zeros(len(cc), h + 2 * r + 2 * m, w + 2 * r + 2 * m, device=crop.device)
    sh = out.shape[1:]
    for b, (i0, j0) in enumerate(cc.tolist()):
        r0, c0 = i0 - r - m, j0 - r - m
        a0, b0, a1, b1 = max(r0, 0), max(c0, 0), min(r0 + sh[0], H), min(c0 + sh[1], W)
        if a1 > a0 and b1 > b0:
            out[b, a0 - r0:a1 - r0, b0 - c0:b1 - c0] = crop[a0:a1, b0:b1].float()
    return out


def _prep_query(q, mask):
    n = mask.sum()
    qz = (q - (q * mask).sum((1, 2), keepdim=True) / n) * mask
    return qz, float((qz ** 2).sum()), n


def window_ncc(fm, qp, mask, method="fft"):
    """The baseline's masked NCC (same formula, map statistics under the mask) at every offset of small map regions.
    fm (B, C, Rh, Rw) region features, qp = _prep_query(...), mask (h, w). -> (B, Rh - h + 1, Rw - w + 1). Offsets o in [0, R - h] never wrap, so the FFT
    size only has to reach R. "fft": per region 2C + 3 FFTs of region size (the query / mask ones, C + 1, are shared); "direct": conv2d with the query / mask
    as kernel (no FFT; h * w * (2C + 1) MACs per output offset)."""
    qz, q2, n = qp
    B, C, Rh, Rw = fm.shape
    h, w = mask.shape
    if method == "direct":
        num = F.conv2d(fm, qz[None])[:, 0]
        ssq = F.conv2d((fm ** 2).sum(1, keepdim=True), mask[None, None])[:, 0]
        sm = F.conv2d(fm.reshape(B * C, 1, Rh, Rw), mask[None, None]).reshape(B, C, Rh - h + 1, Rw - w + 1)
        return num / torch.sqrt((ssq - (sm ** 2).sum(1) / n).clamp_min(1e-6) * q2)
    s = (cv2.getOptimalDFTSize(Rh), cv2.getOptimalDFTSize(Rw))
    Fm = torch.fft.rfft2(fm, s=s)
    Fq = torch.conj(torch.fft.rfft2(qz, s=s))
    Fk = torch.conj(torch.fft.rfft2(mask, s=s))
    num = torch.fft.irfft2((Fm * Fq).sum(1), s=s)
    var = torch.fft.irfft2(torch.fft.rfft2((fm ** 2).sum(1), s=s) * Fk, s=s) - (torch.fft.irfft2(Fm * Fk, s=s) ** 2).sum(1) / n
    return (num / torch.sqrt(var.clamp_min(1e-6) * q2))[:, :Rh - h + 1, :Rw - w + 1]


def _greedy_nms(i, j, v, nms, k):
    """Indices (into the arrays) of the best candidates, best first, each more than nms px (Chebyshev) from every better kept one. v sorted descending."""
    alive, keep = np.ones(len(v), bool), []
    while len(keep) < k and alive.any():
        a = int(np.argmax(alive))
        keep.append(a)
        alive &= ~((np.abs(i - i[a]) <= nms) & (np.abs(j - j[a]) <= nms))
    return keep


def fine_windows(crop, canvas, mask, centres, r, feats=("cfog",), allow=None, nms=8, n_out=N_OUT, struct_mode="tiles", method="fft", chunk=8, seed=0):
    """Exact fine-scale NCC in the (2r+1)^2 offsets around each centre, for each feature in feats ("cfog", "struct") from ONE extraction of the map regions.
    crop (n, m) uint8 tensor, canvas (h, w) uint8 tensor, mask (h, w) float, centres (K, 2) long = top-left offsets (i0, j0) at this scale,
    allow(i, j) -> bool tensor over offset coordinates (None = every valid offset). Valid offsets: 0 <= i <= n - h, 0 <= j <= m - w.
    -> {feat: dict(ij (m, 2) long best first, vals, z_pool, mean_pool, std_pool)}: candidates of overlapping windows are de-duplicated, the allowed ones go
    through a greedy non-maximum suppression (Chebyshev radius nms; the baseline uses a local-maximum pool: same on isolated peaks, may differ when two close
    peaks compete), top n_out. z_pool = (best - mean) / std over ALL allowed candidates of the windows."""
    dev = crop.device
    H, W = crop.shape
    h, w = mask.shape
    mask = mask.float()
    O, m = 2 * r + 1, M_FEAT
    qp = {ft: _prep_query((cfog if ft == "cfog" else structural)(canvas), mask) for ft in feats}
    mu = sd = None
    if "struct" in feats:
        if struct_mode == "pool":
            mom = _Moments()
            for a in range(0, len(centres), chunk):
                mom.add(struct_raw_batch(_regions(crop, centres[a:a + chunk], r, h, w, m))[:, :, m:-m, m:-m])
            mu, sd = mom.get()
        else:
            mu, sd = struct_stats(crop, struct_mode, seed=seed)
        mu, sd = mu.to(dev), sd.to(dev)
    scores = {ft: torch.empty(len(centres), O, O, device=dev) for ft in feats}
    for a in range(0, len(centres), chunk):
        g = _regions(crop, centres[a:a + chunk], r, h, w, m)
        for ft in feats:
            fm = cfog_batch(g) if ft == "cfog" else struct_batch(g, mu, sd)
            scores[ft][a:a + len(g)] = window_ncc(fm[:, :, m:-m, m:-m], qp[ft], mask, method)
    ii = (centres[:, 0, None, None] - r + torch.arange(O, device=dev)[None, :, None]).expand(-1, O, O).reshape(-1)
    jj = (centres[:, 1, None, None] - r + torch.arange(O, device=dev)[None, None, :]).expand(-1, O, O).reshape(-1)
    ok = (ii >= 0) & (ii <= H - h) & (jj >= 0) & (jj <= W - w)
    if allow is not None:
        ok &= allow(ii.clamp(0, H - h), jj.clamp(0, W - w))
    res = {}
    for ft in feats:
        v = scores[ft].reshape(-1)
        sel = ok & torch.isfinite(v)
        i, j, vv = ii[sel].cpu().numpy(), jj[sel].cpu().numpy(), v[sel].cpu().numpy()
        if len(vv) < 2:
            res[ft] = dict(ij=torch.zeros(0, 2, dtype=torch.long), vals=torch.zeros(0), z_pool=-1e9, mean_pool=0.0, std_pool=1.0)
            continue
        o = np.argsort(-vv, kind="stable")
        i, j, vv = i[o], j[o], vv[o]
        first = np.sort(np.unique(i * (W + 1) + j, return_index=True)[1])      # one candidate per offset, its best value
        i, j, vv = i[first], j[first], vv[first]
        keep = _greedy_nms(i, j, vv, nms, n_out)
        mu_p, sd_p = float(vv.mean()), float(max(vv.std(), 1e-9))
        res[ft] = dict(ij=torch.from_numpy(np.stack([i[keep], j[keep]], 1)), vals=torch.from_numpy(vv[keep]), z_pool=float((vv[keep[0]] - mu_p) / sd_p),
                       mean_pool=mu_p, std_pool=sd_p)
    return res


def cascade_core(fine, coarse, allow_c, allow_f, to_fine, nms_c, nms_f, K=32, r=6, fine_struct=None, struct_mode="tiles", method="fft",
                 z_mode="pool", chunk=8, seed=0):
    """The cascade on tensors, without a scene.
    fine = (crop, canvas, mask) at the fine scale, coarse = (crop, canvas, mask) at twice the pixel size; allow_c: bool map over coarse offsets;
    allow_f(i, j) -> bool over fine offsets; to_fine((m, 2) coarse offsets) -> (m, 2) fine offsets of the same ground point; nms_*: pixels;
    K peaks of the coarse map set the windows; r: window radius in fine pixels (default 6 = 2 coarse pixels + 2 slack).
    fine_struct: None = cfog_fine and struct share one extraction (cascade_shared); else its own (crop, canvas, mask) tuple, extraction and windows (cascade).
    z: "pool" = z of each list over the pooled scores of all windows (peak vs neighbours inside windows: smaller and less spread than the baseline's whole-map
    z, which compares the peak with the whole allowed map); "coarse" = cfog_fine's z uses the coarse full-map mean / spread as a proxy of the background
    (struct keeps "pool": no coarse structural map exists). Neither equals the baseline's z; the rank lists are what the fusion uses.
    -> {"cfog_coarse": (ij_coarse, z), "cfog_fine": (ij_fine, z), "struct": (ij_fine, z)}, best first. cfog_coarse is identical to the baseline's."""
    fc, qc, mk = coarse
    ncc = score_orig(cfog(fc), cfog(qc), mk)
    if int(allow_c.sum()) < 2:
        e = (torch.zeros(0, 2, dtype=torch.long), -1e9)
        return {"cfog_coarse": e, "cfog_fine": e, "struct": e}
    ix, iy, v = peaks(ncc, allow_c, nms_c, K)
    mc, sc = ncc[allow_c].mean(), ncc[allow_c].std().clamp(min=1e-9)
    ijc = torch.stack([iy, ix], 1)
    cen = to_fine(ijc).to(fc.device)
    kw = dict(allow=allow_f, nms=nms_f, struct_mode=struct_mode, method=method, chunk=chunk, seed=seed)
    if fine_struct is None:
        res = fine_windows(*fine, cen, r, feats=("cfog", "struct"), **kw)
    else:
        res = {**fine_windows(*fine, cen, r, feats=("cfog",), **kw), **fine_windows(*fine_struct, cen, r, feats=("struct",), **kw)}
    z_f = res["cfog"]["z_pool"]
    if z_mode == "coarse" and len(res["cfog"]["vals"]):
        z_f = float((res["cfog"]["vals"][0] - mc) / sc)
    return {"cfog_coarse": (ijc[:N_OUT], float((v[0] - mc) / sc)), "cfog_fine": (res["cfog"]["ij"], z_f), "struct": (res["struct"]["ij"], res["struct"]["z_pool"])}


# ------------------------------------------------------------------------------------------------------------------ pipeline entry

def _featfn(obj, feat):
    """Feature function of the Cfog object: the fused kernels when it has them, else the torch reference."""
    if getattr(obj, "fused", False) and feat in FUSED:
        return lambda x: FUSED[feat](x, False)[0]
    return feat


def _geom(obj, f, img, north, folder, gsd, px, py, err_cfg, dyaw, dscale):
    """The per-scale setup of Cfog.one: canvas, eroded mask, crop and the world <-> pixel mapping."""
    canvas, mask = canvas_of(f, img, north, gsd, CELL, err_cfg, dyaw, dscale)
    mask = cv2.erode((mask > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    hq, wq = canvas.shape
    half = PRIOR_M + hq * gsd / 2
    n = int(math.ceil(2 * half / gsd))
    crop, wx0, wy0 = obj.crop(folder, gsd, px - half, py + half, n)
    dev = obj.dev
    return dict(gsd=gsd, hq=hq, wq=wq, n=n, wx0=wx0, wy0=wy0, px=px, py=py, dev=dev,
                crop=torch.from_numpy(crop).to(dev), canvas=torch.from_numpy(canvas).to(dev), mask=torch.from_numpy(mask).to(dev))


def _world(G, ij):
    """Offsets (m, 2) = (i, j) -> world centre x, y of the photo (double tensors)."""
    ij = ij.cpu().double()
    return G["wx0"] + (G["wq"] / 2 + ij[:, 1]) * G["gsd"], G["wy0"] - (G["hq"] / 2 + ij[:, 0]) * G["gsd"]


def _allow_map(G, shape):
    ys = G["wy0"] - (G["hq"] / 2 + torch.arange(shape[0], device=G["dev"])) * G["gsd"]
    xs = G["wx0"] + (G["wq"] / 2 + torch.arange(shape[1], device=G["dev"])) * G["gsd"]
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.hypot(xx - G["px"], yy - G["py"]) <= PRIOR_M


def _allow_fn(G):
    def fn(i, j):
        x = G["wx0"] + (G["wq"] / 2 + j.double()) * G["gsd"]
        y = G["wy0"] - (G["hq"] / 2 + i.double()) * G["gsd"]
        return torch.hypot(x - G["px"], y - G["py"]) <= PRIOR_M
    return fn


def _spots(G, ij):
    x, y = _world(G, ij)
    return [(float(a), float(b)) for a, b in zip(x, y)]


def _one_full(obj, G, feat, impl):
    """Cfog.one with the full-map scorer of impl. -> (spots, z)."""
    ff = _featfn(obj, feat)
    fm, q = ff(G["crop"]), ff(G["canvas"])
    allow = _allow_map(G, (G["n"] - G["hq"] + 1, G["n"] - G["wq"] + 1))
    ij, v, z, _ = search_full(fm, q, G["mask"], allow, max(1, int(HIT_M / G["gsd"])), N_OUT, impl)
    return (_spots(G, ij), z) if len(ij) else ([], -1e9)


def locate_v2(cfog_obj, f, scene, folder, px, py, err_cfg=None, dyaw=0.0, dscale=1.0, impl="orig", **opts):
    """Same contract as Cfog.locate: {"cfog_fine" | "cfog_coarse" | "struct": (spots best first, z)}. impl: see VERSIONS.
    opts (cascade / cascade_shared): K=32 peaks, r=None window radius in fine px (default 6 = 2 coarse px + 2), struct_mode="tiles"|"exact"|"pool",
    method="fft"|"direct", z_mode="pool"|"coarse", chunk=8. The cascade computes window features with the torch batched versions (not the fused kernel)."""
    if impl not in VERSIONS:
        raise ValueError(f"impl {impl!r} not in {list(VERSIONS)}")
    if impl == "orig":
        return cfog_obj.locate(f, scene, folder, px, py, err_cfg, dyaw, dscale)
    img = load_frame(f["path"], f["cam"])
    north = scene.north_az(float(f["lat"]), float(f["lon"]))
    fine, coarse = band_of(f["gsd"])
    ec = err_cfg or {}
    args = (f, img, north, folder)
    out = {}
    if impl in ("ssd", "ssd_zm"):
        for name, gsd, feat in (("cfog_fine", fine, cfog), ("cfog_coarse", coarse, cfog), ("struct", fine, structural)):
            G = _geom(cfog_obj, *args, gsd, px, py, ec, dyaw, dscale)
            out[name] = _one_full(cfog_obj, G, feat, impl if feat is cfog else "orig")
            del G
            if cfog_obj.dev == "cuda":
                torch.cuda.empty_cache()
        return out
    shared = impl == "cascade_shared"
    r = opts.get("r")
    r = int(r) if r is not None else 6
    Gc = _geom(cfog_obj, *args, coarse, px, py, ec, dyaw, dscale)
    Gf = _geom(cfog_obj, *args, fine, px, py, ec, dyaw, dscale)
    Gs = None if shared else _geom(cfog_obj, *args, fine, px, py, ec, dyaw, dscale)     # cascade: struct reads its own crop and builds its own canvas

    def to_fine(ijc):
        x, y = _world(Gc, ijc)
        return torch.stack([torch.round((Gf["wy0"] - y) / fine - Gf["hq"] / 2), torch.round((x - Gf["wx0"]) / fine - Gf["wq"] / 2)], 1).long()

    res = cascade_core((Gf["crop"], Gf["canvas"], Gf["mask"]), (Gc["crop"], Gc["canvas"], Gc["mask"]),
                       _allow_map(Gc, (Gc["n"] - Gc["hq"] + 1, Gc["n"] - Gc["wq"] + 1)), _allow_fn(Gf), to_fine,
                       max(1, int(HIT_M / coarse)), max(1, int(HIT_M / fine)), K=int(opts.get("K", 32)), r=r,
                       fine_struct=None if shared else (Gs["crop"], Gs["canvas"], Gs["mask"]),
                       struct_mode=opts.get("struct_mode", "tiles"), method=opts.get("method", "fft"), z_mode=opts.get("z_mode", "pool"),
                       chunk=int(opts.get("chunk", 8)))
    for name, G in (("cfog_fine", Gf), ("cfog_coarse", Gc), ("struct", Gf)):
        ij, z = res[name]
        out[name] = (_spots(G, ij), z) if len(ij) else ([], z)
    return out


# ------------------------------------------------------------------------------------------------------------------ cost model

def fft_counts(impl, K=32):
    """FFT calls per locate: full-size per ranker (C = 9 channels, 8 structural) and, for the cascade, small-region FFTs per ranker
    (K * (2C + 3) + C + 1 for cfog; K * (2 * 8 + 3) + 8 + 1 for struct)."""
    if impl == "orig":
        return dict(fine_cfog=31, coarse_cfog=31, struct=28)
    if impl == "ssd":
        return dict(fine_cfog=22, coarse_cfog=22, struct=28)
    if impl == "ssd_zm":
        return dict(fine_cfog=23, coarse_cfog=23, struct=28)
    return dict(fine_cfog=0, coarse_cfog=31, struct=0, win_cfog=K * 21 + 10, win_struct=K * 19 + 9)


def est_ms(impl, n_fine, hq, wq=None, K=32, r=6, bw_gbs=102.4, eff=0.65):
    """Bandwidth model of the FFT work only, ms per photo on a memory-bound GPU: a full-size 2-D real FFT of an N x N array moves ~4 passes over the half
    complex spectrum, ~16 N^2 bytes; coarse crops have half the side. Element-wise kernels, feature kernels and region extraction are not included, so
    absolute values are lower bounds; the ratios between versions are the useful part."""
    wq = wq or hq
    c = fft_counts(impl, K)

    def bytes_ms(a, b):
        return 16.0 * a * b / (bw_gbs * 1e9 * eff) * 1e3

    ms = (c["fine_cfog"] + c["struct"]) * bytes_ms(n_fine, n_fine) + c["coarse_cfog"] * bytes_ms(n_fine // 2, n_fine // 2)
    if "win_cfog" in c:
        Rh, Rw = cv2.getOptimalDFTSize(hq + 2 * r), cv2.getOptimalDFTSize(wq + 2 * r)
        ms += (c["win_cfog"] + c["win_struct"]) * bytes_ms(Rh, Rw)
    return ms
