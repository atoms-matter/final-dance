"""UAV-VisLoc -> benchmark_data/queries.json (+ benchmark_data/queries_small.json) + preprocessed query images.

Per image: scale to --gsd metres/pixel, rotate north-up, prior = random point within 5 km of the truth.
  * Rotation: counter-clockwise by -Phi1 (measured against satellite imagery with scripts/calibrate_visloc.py:
    error ~3 deg on 8/8 good matches). Region 07 has no Phi1: left unrotated, heading_deg = null.
  * Scale: native gsd = 2 * (height - ground_elev[region]) * tan(fov[camera] / 2) / image_width, with fov per camera
    (image size) and ground_elev per region from nadir/visloc_calibration.json. Uncalibrated regions are skipped,
    images outside the region's verified height range and the images used for calibration are excluded.
The CSV lat/lon is the image centre, so it is the ground truth; rotation keeps the centre at the canvas centre.
--gsd must equal the --gsd used to build the tiles.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from nadir import io as nio
from nadir import visloc
from nadir.geo import random_point_within

C = visloc.COLS


def preprocess(img, agl_m, heading, gsd, fov_deg):
    h, w = img.shape[:2]
    scale = 2 * agl_m * np.tan(np.radians(fov_deg) / 2) / w / gsd  # native gsd / target gsd
    img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    if heading is None:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -heading, 1.0)  # cv2: positive angle = counter-clockwise
    nw, nh = int(h * abs(M[0, 1]) + w * abs(M[0, 0])), int(h * abs(M[0, 0]) + w * abs(M[0, 1]))
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh))


def pick_spread_over_height(df, n, rng):
    """n rows, one random row from each of n equal-count height bins (so heights are covered evenly)."""
    order = df.sort_values(C["alt"]).index.to_numpy()
    bins = np.array_split(order, min(n, len(order)))
    return [rng.choice(b) for b in bins]


def summary(queries, name):
    print(f"\n{name}: {len(queries)} queries")
    for r in sorted({v["region"] for v in queries.values()}):
        h = [v["altitude_m"] for v in queries.values() if v["region"] == r]
        print(f"  region {r}: {len(h):3d} queries, height {min(h):.0f}-{max(h):.0f} m")


def make_small(queries, n_total, rng, n_bins=6):
    """~n_total queries: equal quota per region; inside a region, equal-WIDTH height bins are taken round-robin so the
    whole height range is covered even when most images sit at one height."""
    regs = sorted({v["region"] for v in queries.values()})
    quota = round(n_total / len(regs))
    small = {}
    for r in regs:
        ids = [q for q, v in queries.items() if v["region"] == r]
        h = np.array([queries[q]["altitude_m"] for q in ids])
        b = np.minimum(((h - h.min()) / max(np.ptp(h), 1e-9) * n_bins).astype(int), n_bins - 1)
        bins = [list(rng.permutation([q for q, bi in zip(ids, b) if bi == k])) for k in range(n_bins)]
        bins = [x for x in bins if x]
        while len([q for q in small if queries[q]["region"] == r]) < min(quota, len(ids)):
            for x in bins:
                if x and len([q for q in small if queries[q]["region"] == r]) < quota:
                    q = str(x.pop())
                    small[q] = queries[q]  # same dict -> same image path in benchmark_data/queries/
    return small


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/UAV-VisLoc")
    ap.add_argument("--regions", nargs="+", default=None, help="default: all regions found under --root")
    ap.add_argument("--per-region", type=int, default=60)
    ap.add_argument("--gsd", type=float, default=1.0, help="metres/pixel of the preprocessed query (= tile gsd)")
    ap.add_argument("--calibration", default="nadir/visloc_calibration.json")
    ap.add_argument("--out-json", default="benchmark_data/queries.json")
    ap.add_argument("--out-dir", default="benchmark_data/queries")
    ap.add_argument("--small-json", default="benchmark_data/queries_small.json")
    ap.add_argument("--small-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cal = json.load(open(args.calibration))
    rng = np.random.default_rng(args.seed)
    queries = {}
    new_id = nio.id_counter(queries, "q_", 4)
    os.makedirs(args.out_dir, exist_ok=True)
    for r in args.regions or visloc.regions(args.root):
        info = cal["regions"].get(r)
        if not info or not info["calibrated"]:
            print(f"region {r}: skipped (not calibrated)")
            continue
        df = visloc.load_region(args.root, r)
        df = df[~df[C["filename"]].isin(cal["calibration_images"].get(r, []))]  # keep calibration images out
        lo, hi = info["verified_height_m"]
        df = df[(df[C["alt"]] >= lo) & (df[C["alt"]] <= hi)]  # only heights the calibration was verified at
        for i in pick_spread_over_height(df, args.per_region, rng):
            row = df.loc[i]
            img = cv2.imread(os.path.join(args.root, r, "drone", str(row[C["filename"]])))
            if img is None:
                continue
            height, heading = float(row[C["alt"]]), (float(row[C["heading"]]) if C["heading"] in df.columns else None)
            fov = cal["fov_deg"][f"{img.shape[1]}x{img.shape[0]}"]
            agl = height - info["ground_elev_m"]
            qid = new_id()
            path = os.path.join(args.out_dir, f"{qid}.png")
            cv2.imwrite(path, preprocess(img, agl, heading, args.gsd, fov))
            lat, lon = float(row[C["lat"]]), float(row[C["lon"]])
            plat, plon = random_point_within(lat, lon, 5000, rng)
            queries[qid] = dict(image=path, modality="EO", gt_lat=lat, gt_lon=lon, prior_lat=float(plat), prior_lon=float(plon),
                                altitude_m=height, heading_deg=heading, gsd_m=args.gsd, region=r)
    nio.save_json(queries, args.out_json)
    small = make_small(queries, args.small_n, np.random.default_rng(args.seed))
    nio.save_json(small, args.small_json)
    summary(queries, args.out_json)
    summary(small, args.small_json)


if __name__ == "__main__":
    main()
