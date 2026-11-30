"""Structural gradient-map ranker: the 8-channel structural matcher from the Kaggle benchmark
as a drop-in score file for the IR fusion.

Same interface and output format as scripts/cfog_rank.py:

    runs/scores_structural_<gsd>m[_<tag>].npz   (scores, tid, qid)

so it can be fused with CFOG and MegaLoc+VLAD by scripts/fuse_ir_structural.py.

Channels are unsigned oriented gradients soft-binned with max(0, cos(2*(angle-centre))),
8 bins by default, a 3x3 blur, and per-channel z-scoring. That is the `_channels`
implementation in the Kaggle benchmark (`_channels` in `scripts/benchmark_boson_v3.py`), not CFOG's
abs-projection + per-pixel L2. The masked NCC and tile max-pooling are the same as
cfog_rank.py, so the two score files are comparable.

    python scripts/structural_rank.py --root data/raw/thermal_uav \
        --tiles data/tiles_ir_256/tiles.json --queries benchmark_data/queries_ir_small.json \
        --tag ir_small_t256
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
from nadir.geo import dist_to_bounds_m, latlon_to_px, meters_per_deg
from nadir import thermal
from nadir.visloc import SatMap

dev = "cuda" if torch.cuda.is_available() else "cpu"


def structural(gray, bins, ksize, sigma, normalize="zscore"):
    """(bins, H, W) float32 oriented-gradient channels of a grayscale image.

    normalize:
      zscore  per-channel mean 0 / std 1 (the benchmark matcher's default)
      l2      per-pixel L2 over the orientation axis (CFOG's normalisation)
      none    raw responses
    """
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    ch = []
    for b in range(bins):
        centre = np.pi * b / bins
        x = mag * np.maximum(0.0, np.cos(2.0 * (ang - centre)))
        if ksize:
            x = cv2.GaussianBlur(x, (ksize, ksize), sigma)
        if normalize == "zscore":
            x = (x - x.mean()) / (x.std() + 1e-6)
        ch.append(x)
    f = np.stack(ch).astype(np.float32)
    if normalize == "l2":
        f = f / (np.linalg.norm(f, axis=0, keepdims=True) + 1e-6)
    return f


def masked_ncc(Fm, Fsq, shape, q, mask, H0, W0):
    """NCC of query channels q with a masked map whose rfft2 is Fm; same as cfog_rank.py.

    Map statistics are taken under the mask only. Returns (H - h + 1, W - w + 1)."""
    H, W = shape
    n = mask.sum()
    qz = (q - (q * mask).sum((1, 2), keepdim=True) / n) * mask
    Fk = torch.conj(torch.fft.rfft2(mask, s=(H, W)))
    num = torch.fft.irfft2((Fm * torch.conj(torch.fft.rfft2(qz, s=(H, W)))).sum(0), s=(H, W))
    var_m = torch.fft.irfft2(Fsq * Fk, s=(H, W))
    for c in range(len(Fm)):
        var_m -= torch.fft.irfft2(Fm[c] * Fk, s=(H, W)) ** 2 / n
    out = num / torch.sqrt(var_m.clamp_min(1e-6) * (qz ** 2).sum())
    h, w = mask.shape
    return out[:H0 - h + 1, :W0 - w + 1]


def map_fft(f):
    """rfft2 of the map channels and of their squares summed over channels, FFT-friendly size."""
    s = (cv2.getOptimalDFTSize(f.shape[1]), cv2.getOptimalDFTSize(f.shape[2]))
    return torch.fft.rfft2(f, s=s), torch.fft.rfft2((f ** 2).sum(0), s=s), s


def region_map(root, region, gsd, bins, ksize, sigma, normalize):
    m = thermal.ThermalMap(root) if region.startswith("thermal_") else SatMap(root, region)
    lat_c, lon_c = (m.lat_min + m.lat_max) / 2, (m.lon_min + m.lon_max) / 2
    mlat, mlon = meters_per_deg(lat_c)
    wm, hm = (m.lon_max - m.lon_min) * mlon, (m.lat_max - m.lat_min) * mlat
    img = m.crop(lat_c, lon_c, wm, hm, gsd)
    f = torch.from_numpy(structural(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), bins, ksize, sigma, normalize)).to(dev)
    b = dict(lat_min=m.lat_min, lat_max=m.lat_max, lon_min=m.lon_min, lon_max=m.lon_max)
    return f, b, tuple(f.shape[1:])


def query_feat(path, gsd_q, gsd, bins, ksize, sigma, normalize, err_scale=1.0, err_rot=0.0):
    """Query channels + valid-pixel mask, resampled to the correlation GSD."""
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
    f = structural(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), bins, ksize, sigma, normalize)
    return torch.from_numpy(f).to(dev), torch.from_numpy(mask).to(dev)


def self_test():
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.random((300, 400)).astype(np.float32) * 255, (0, 0), 3)
    f = torch.from_numpy(structural(big, 8, 3, 0.0, "zscore")).to(dev)
    q, mask = f[:, 120:180, 200:280].clone(), torch.ones(60, 80, device=dev)
    mask[:10, :10] = 0
    ncc = masked_ncc(torch.fft.rfft2(f, s=(320, 405)), torch.fft.rfft2((f ** 2).sum(0), s=(320, 405)),
                     (320, 405), q * mask, mask, 300, 400)
    y, x = np.unravel_index(int(ncc.argmax()), ncc.shape)
    assert (y, x) == (120, 200) and abs(float(ncc.max()) - 1) < 1e-3, (y, x, float(ncc.max()))
    print("structural self-test OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default="benchmark_data/queries.json")
    ap.add_argument("--tiles", default="data/tiles/tiles.json")
    ap.add_argument("--root", default="data/raw/UAV-VisLoc")
    ap.add_argument("--regions", nargs="+", default=None, help="default: every region with queries")
    ap.add_argument("--gsd", type=float, default=4.0, help="m/px of the correlation")
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--ksize", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--normalize", default="zscore", choices=["zscore", "l2", "none"])
    ap.add_argument("--radius-m", type=float, default=5000)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="", help="appended to the output name, e.g. t512")
    ap.add_argument("--err-scale", type=float, default=1.0)
    ap.add_argument("--err-rot", type=float, default=0.0)
    ap.add_argument("--whole-map", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    queries, tiles = nio.load_queries(args.queries), nio.load_tiles(args.tiles)
    args.regions = args.regions or sorted({v["region"] for v in queries.values()})
    qid = [q for q in queries if queries[q]["region"] in args.regions]
    tid = [t for t in tiles if tiles[t]["region"] in args.regions]
    T = pd.DataFrame([tiles[t] for t in tid])
    ms = []
    S = np.full((len(qid), len(tid)), -np.inf, np.float32)
    prep = 0.0
    for r in args.regions:
        t0 = time.perf_counter()
        f, b, (H0, W0) = region_map(args.root, r, args.gsd, args.bins, args.ksize, args.sigma, args.normalize)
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
            qf, mask = query_feat(queries[q]["image"], queries[q]["gsd_m"], args.gsd, args.bins,
                                  args.ksize, args.sigma, args.normalize, args.err_scale, args.err_rot)
            h, w = mask.shape
            js = range(len(cols))
            ya = xa = 0
            if not args.whole_map:
                js = np.flatnonzero(dist_to_bounds_m(queries[q]["prior_lat"], queries[q]["prior_lon"], T.lat_min.values[cols],
                                                     T.lat_max.values[cols], T.lon_min.values[cols],
                                                     T.lon_max.values[cols]) <= args.radius_m)
                ya, xa = max(0, int(y0[js].min()) - h // 2 - 1), max(0, int(x0[js].min()) - w // 2 - 1)
                yb, xb = min(H0, int(np.ceil(y1[js].max())) + h + 1), min(W0, int(np.ceil(x1[js].max())) + w + 1)
                Fm, Fsq, shape = map_fft(f[:, ya:yb, xa:xb])
                ncc = masked_ncc(Fm, Fsq, shape, qf, mask, yb - ya, xb - xa)
            else:
                ncc = masked_ncc(Fm, Fsq, shape, qf, mask, H0, W0)
            full = torch.full((H0, W0), -float("inf"), device=dev)
            full[ya + h // 2:ya + h // 2 + ncc.shape[0], xa + w // 2:xa + w // 2 + ncc.shape[1]] = ncc
            vals = []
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
    tag = (f"structural_{args.gsd:g}m{args.normalize}" + ("_wholemap" if args.whole_map else "")
           + (f"_{args.tag}" if args.tag else "")
           + (f"_es{args.err_scale:g}" if args.err_scale != 1 else "")
           + (f"_er{args.err_rot:g}" if args.err_rot else ""))
    os.makedirs(args.runs, exist_ok=True)
    np.savez(os.path.join(args.runs, f"scores_{tag}.npz"), scores=S, tid=np.array(tid), qid=np.array(qid))
    rows = []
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
