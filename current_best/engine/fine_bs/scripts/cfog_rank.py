"""CFOG gradient-map ranker (IDEA-048): a learned-weights-free score for every (query, tile) pair, to add to the
descriptor fusion with retrieve.py --extra-scores. CFOG (channel features of oriented gradients, Ye et al. 2017): per
pixel, the absolute gradient response in --bins unsigned directions (0-180 deg, so contrast polarity does not matter),
Gaussian-smoothed, L2-normalised over the directions. The north-up query is slid over the whole region map (resampled to
--gsd) with masked normalised cross-correlation (FFT on the GPU; black rotation corners masked out). A tile's score = the
best correlation with the query centre inside the tile box. Needs the query's scale and heading: alone it held up to
~5-10% scale and ~5 deg heading error (local dev); inside the fusion it never fell below the fusion without it.
Full UAV-VisLoc (360 queries, 512 m tiles), right tile ranked 1st: MegaLoc + VLAD 0.819, + CFOG at 4 m/px 0.883
(held-out regions 02 + 11: 0.808 -> 0.900). 4 m/px matched 2 m/px at about a third of the time (~85 ms per query on
a Kaggle GPU). Each query is correlated only over the map window holding its candidate tiles (5 km around the prior),
so the cost does not grow with the map size; --whole-map gives the same scores on small maps.

Writes runs/scores_cfog_<gsd>m[_<tag>].npz (scores, tid, qid) and prints CFOG-alone recall and ms per query.
  python scripts/cfog_rank.py
  python scripts/retrieve.py        # adds runs/scores_cfog_4m.npz by default
IR (regions thermal_*; copied from main, only region_map differs): --root data/raw/thermal_uav --tiles data/tiles_ir/tiles.json
  --queries benchmark_data/queries_ir_small.json --tag ir_small (the ThermalMap of ref.tif replaces SatMap).
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd
import torch

from nadir import io as nio
from nadir.determinism import set_deterministic
from nadir.geo import dist_to_bounds_m, latlon_to_px, meters_per_deg
from nadir import thermal
from nadir.visloc import SatMap

dev = "cuda" if torch.cuda.is_available() else "cpu"


def cfog(gray, bins, sigma):
    """(bins, H, W) float32 oriented-gradient channels of a grayscale image."""
    g = gray.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    th = np.pi * np.arange(bins) / bins
    # channel by channel and in place: the whole-map features at 2 m/px are 9 x 27 M floats, and the one-expression form (stack, roll twice, divide) holds ~5 copies of them
    f = np.empty((bins,) + g.shape, np.float32)
    for c, t in enumerate(th):
        f[c] = cv2.GaussianBlur(np.abs(gx * np.cos(t) + gy * np.sin(t)), (0, 0), sigma)
    del gx, gy
    prev, first = f[-1].copy(), f[0].copy()  # smooth along the direction axis (circular)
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


def masked_ncc(Fm, Fsq, shape, q, mask, H0, W0):
    """NCC of query channels q (C, h, w) with mask (h, w) at every top-left offset of the map whose rfft2 is Fm (C, ...);
    Fsq = rfft2 of the map squared and summed over channels.
    Map statistics are taken under the mask only. Returns (H - h + 1, W - w + 1)."""
    H, W = shape  # FFT size (>= map size; offsets that would wrap are cut below)
    n = mask.sum()
    qz = (q - (q * mask).sum((1, 2), keepdim=True) / n) * mask
    Fk = torch.conj(torch.fft.rfft2(mask, s=(H, W)))
    acc = torch.zeros_like(Fm[0])  # sum channels before the inverse, one channel at a time (a 9-channel product is another map-sized copy)
    for c in range(len(Fm)):
        acc += Fm[c] * torch.conj(torch.fft.rfft2(qz[c], s=(H, W)))
    num = torch.fft.irfft2(acc, s=(H, W))
    del acc
    var_m = torch.fft.irfft2(Fsq * Fk, s=(H, W))
    for c in range(len(Fm)):  # one channel at a time: sum of map values under the mask, squared
        var_m -= torch.fft.irfft2(Fm[c] * Fk, s=(H, W)) ** 2 / n
    out = num / torch.sqrt(var_m.clamp_min(1e-6) * (qz ** 2).sum())
    h, w = mask.shape
    return out[:H0 - h + 1, :W0 - w + 1]


def map_fft(f):
    """rfft2 of the map channels and of their squares summed over channels, at an FFT-friendly size: a prime factor
    (03: 4432 = 16 x 277) makes cuFFT ask for GBs. Half precision is no option: the masked sums (~1e5 pixels) overflow
    float16 (max 65504) and the variance is a difference of two large near-equal numbers."""
    s = (cv2.getOptimalDFTSize(f.shape[1]), cv2.getOptimalDFTSize(f.shape[2]))
    # one channel at a time: a single batched rfft2 of all channels plus the squared copy needs several GiB of cuFFT workspace at 2 m/px (8 GB GPUs run out)
    Fm = torch.empty((f.shape[0], s[0], s[1] // 2 + 1), dtype=torch.complex64, device=f.device)
    sq = torch.zeros(f.shape[1:], dtype=f.dtype, device=f.device)
    for c in range(f.shape[0]):
        Fm[c] = torch.fft.rfft2(f[c], s=s)
        sq += f[c] ** 2
    return Fm, torch.fft.rfft2(sq, s=s), s


def region_map(root, region, gsd, bins, sigma):
    m = thermal.ThermalMap(root) if region.startswith("thermal_") else SatMap(root, region)  # thermal_*: one shared reference map (--root data/raw/thermal_uav)
    lat_c, lon_c = (m.lat_min + m.lat_max) / 2, (m.lon_min + m.lon_max) / 2
    mlat, mlon = meters_per_deg(lat_c)
    wm, hm = (m.lon_max - m.lon_min) * mlon, (m.lat_max - m.lat_min) * mlat
    img = m.crop(lat_c, lon_c, wm, hm, gsd)
    f = torch.from_numpy(cfog(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), bins, sigma)).to(dev)
    b = dict(lat_min=m.lat_min, lat_max=m.lat_max, lon_min=m.lon_min, lon_max=m.lon_max)
    return f, b, tuple(f.shape[1:])


def query_feat(path, gsd_q, gsd, bins, sigma, err_scale=1.0, err_rot=0.0):
    """err_scale / err_rot: simulated metadata error (scale factor, degrees counter-clockwise) applied to the finished
    north-up query; rotation adds black corners, which the mask drops."""
    img = cv2.imread(path)
    s = gsd_q / gsd * err_scale
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if err_rot:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), err_rot, 1.0)
        nw, nh = int(h * abs(M[0, 1]) + w * abs(M[0, 0])), int(h * abs(M[0, 0]) + w * abs(M[0, 1]))
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        img = cv2.warpAffine(img, M, (nw, nh))
    mask = cv2.erode((img.max(2) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    f = cfog(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), bins, sigma)
    return torch.from_numpy(f).to(dev), torch.from_numpy(mask).to(dev)


def self_test():
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.random((300, 400)).astype(np.float32) * 255, (0, 0), 3)
    f = torch.from_numpy(cfog(big, 8, 1.0)).to(dev)
    q, mask = f[:, 120:180, 200:280].clone(), torch.ones(60, 80, device=dev)
    mask[:10, :10] = 0
    ncc = masked_ncc(torch.fft.rfft2(f, s=(320, 405)), torch.fft.rfft2((f ** 2).sum(0), s=(320, 405)), (320, 405), q * mask, mask, 300, 400)
    y, x = np.unravel_index(int(ncc.argmax()), ncc.shape)
    assert (y, x) == (120, 200) and abs(float(ncc.max()) - 1) < 1e-3, (y, x, float(ncc.max()))
    print("cfog self-test OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default="benchmark_data/queries.json")
    ap.add_argument("--tiles", default="data/tiles/tiles.json")
    ap.add_argument("--root", default="data/raw/UAV-VisLoc")
    ap.add_argument("--regions", nargs="+", default=None, help="default: every region with queries")
    ap.add_argument("--gsd", type=float, default=4.0, help="m/px of the correlation (map and query resampled to it)")
    ap.add_argument("--bins", type=int, default=9)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--radius-m", type=float, default=5000)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="", help="appended to the output name, e.g. t512")
    ap.add_argument("--err-scale", type=float, default=1.0, help="robustness test: query scale off by this factor")
    ap.add_argument("--err-rot", type=float, default=0.0, help="robustness test: query heading off by this many degrees")
    ap.add_argument("--whole-map", action="store_true",
                    help="correlate each query over the whole region map instead of only the window of its candidate "
                         "tiles (same scores; faster only when the map is small and has many queries)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    set_deterministic()
    if args.self_test:
        return self_test()

    queries, tiles = nio.load_queries(args.queries), nio.load_tiles(args.tiles)
    args.regions = args.regions or sorted({v["region"] for v in queries.values()})
    qid = [q for q in queries if queries[q]["region"] in args.regions]
    tid = [t for t in tiles if tiles[t]["region"] in args.regions]
    T = pd.DataFrame([tiles[t] for t in tid])
    ms = []
    S = np.full((len(qid), len(tid)), -np.inf, np.float32)  # CFOG score of every (query, tile) in the query's region
    prep = 0.0  # one-off map work (read, resample, CFOG, FFT), seconds
    for r in args.regions:
        t0 = time.perf_counter()
        f, b, (H0, W0) = region_map(args.root, r, args.gsd, args.bins, args.sigma)
        if args.whole_map:
            Fm, Fsq, shape = map_fft(f)
        torch.cuda.synchronize() if dev == "cuda" else None
        prep += time.perf_counter() - t0
        cols = np.flatnonzero(T.region.values == r)
        x0, y0 = latlon_to_px(T.lat_max.values[cols], T.lon_min.values[cols], b, W0, H0)
        x1, y1 = latlon_to_px(T.lat_min.values[cols], T.lon_max.values[cols], b, W0, H0)
        for i, q in enumerate(qid):
            if queries[q]["region"] != r:
                continue
            t0 = time.perf_counter()
            qf, mask = query_feat(queries[q]["image"], queries[q]["gsd_m"], args.gsd, args.bins, args.sigma,
                                  args.err_scale, args.err_rot)
            h, w = mask.shape
            js = range(len(cols))
            ya = xa = 0
            if not args.whole_map:  # window = candidate tile boxes, grown so a query centred on their edge still fits
                js = np.flatnonzero(dist_to_bounds_m(queries[q]["prior_lat"], queries[q]["prior_lon"], T.lat_min.values[cols],
                                                     T.lat_max.values[cols], T.lon_min.values[cols],
                                                     T.lon_max.values[cols]) <= args.radius_m)
                ya, xa = max(0, int(y0[js].min()) - h // 2 - 1), max(0, int(x0[js].min()) - w // 2 - 1)
                yb, xb = min(H0, int(np.ceil(y1[js].max())) + h + 1), min(W0, int(np.ceil(x1[js].max())) + w + 1)
                Fm, Fsq, shape = map_fft(f[:, ya:yb, xa:xb])
                ncc = masked_ncc(Fm, Fsq, shape, qf, mask, yb - ya, xb - xa)
            else:
                ncc = masked_ncc(Fm, Fsq, shape, qf, mask, H0, W0)
            # shift so that index (y, x) = query centre at map pixel (y, x); offsets outside stay -inf
            full = torch.full((H0, W0), -float("inf"), device=dev)
            full[ya + h // 2:ya + h // 2 + ncc.shape[0], xa + w // 2:xa + w // 2 + ncc.shape[1]] = ncc
            vals = []  # one device->host copy per query: with 256 m tiles a query has thousands of candidate boxes
            for j in js:
                ya, yb, xa, xb = (int(max(0, np.floor(y0[j]))), int(np.ceil(y1[j])), int(max(0, np.floor(x0[j]))),
                                  int(np.ceil(x1[j])))
                vals.append(full[ya:yb, xa:xb].max() if yb > ya and xb > xa else full.new_tensor(-float("inf")))
            if vals:
                S[i, cols[js]] = torch.stack(vals).cpu().numpy()
            torch.cuda.synchronize() if dev == "cuda" else None
            ms.append(1000 * (time.perf_counter() - t0))
        del f, Fm, Fsq
        torch.cuda.empty_cache()
        print(f"region {r} done, map {W0} x {H0} px at {args.gsd:g} m/px, {len(ms)} queries so far")
    S = np.where(np.isfinite(S), S, np.nanmin(np.where(np.isfinite(S), S, np.nan)))
    tag = f"cfog_{args.gsd:g}m" + ("_wholemap" if args.whole_map else "") + (f"_{args.tag}" if args.tag else "") + (f"_es{args.err_scale:g}" if args.err_scale != 1 else "") \
        + (f"_er{args.err_rot:g}" if args.err_rot else "")
    os.makedirs(args.runs, exist_ok=True)
    np.savez(os.path.join(args.runs, f"scores_{tag}.npz"), scores=S, tid=np.array(tid), qid=np.array(qid), ms=np.array(ms))
    rows = []  # CFOG alone, native K, candidates = prior disc as in retrieve.py
    for i, q in enumerate(qid):
        v = queries[q]
        cand = np.flatnonzero((T.region.values == v["region"]) &
                              (dist_to_bounds_m(v["prior_lat"], v["prior_lon"], T.lat_min.values, T.lat_max.values,
                                                T.lon_min.values, T.lon_max.values) <= args.radius_m))
        top = cand[np.argsort(-S[i, cand])]
        pos = ((T.lat_min.values <= v["gt_lat"]) & (v["gt_lat"] <= T.lat_max.values) &
               (T.lon_min.values <= v["gt_lon"]) & (v["gt_lon"] <= T.lon_max.values))
        rows.append(dict(region=v["region"], **{f"R@{k}": bool(pos[top[:k]].any()) for k in (1, 5, 10, 20)}))
    df = pd.DataFrame(rows)
    print(pd.concat([df.groupby("region").mean(), df.drop(columns="region").mean().to_frame("all").T]).round(3).to_string())
    print(f"wrote {args.runs}/scores_{tag}.npz; {np.median(ms):.0f} ms per query (median, GPU, incl. query load), "
          f"mean {np.mean(ms):.0f} ms; one-off map preparation {prep:.0f} s for {len(args.regions)} regions")


if __name__ == "__main__":
    main()
