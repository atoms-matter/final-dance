"""Visual check of queries.json: for random queries, (--per-region per region) cut the satellite map around the ground-truth point at the same
GSD and ground size as the query image, and save  query | satellite  side by side to results/checks/.
If scale is right, fields/roads/buildings have the same size in both halves; if north-alignment is right they point
the same way (the query has black corners from rotation)."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from nadir import io as nio
from nadir import thermal, visloc

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--queries", default="benchmark_data/queries_small.json")
ap.add_argument("--root", default="data/raw/UAV-VisLoc")
ap.add_argument("--thermal-root", default="data/raw/thermal_uav", help="for regions named thermal_*")
ap.add_argument("--out-dir", default="results/checks")
ap.add_argument("--per-region", type=int, default=2)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

queries = nio.load_queries(args.queries)
rng = np.random.default_rng(args.seed)
os.makedirs(args.out_dir, exist_ok=True)
maps, ids, thermal_map = {}, [], None
for r in sorted({v["region"] for v in queries.values()}):  # regions whose map we can open (09 has 4 tifs: skipped)
    try:
        if r.startswith("thermal_"):  # all thermal places share one reference map
            thermal_map = thermal_map or thermal.ThermalMap(args.thermal_root)
            maps[r] = thermal_map
        else:
            maps[r] = visloc.SatMap(args.root, r)
    except FileNotFoundError as e:
        print("skipping region", r, "-", e)
by_region = {r: [q for q, v in queries.items() if v["region"] == r] for r in maps}
for r in sorted(maps):  # args.per_region random queries per region
    ids += [str(q) for q in rng.choice(by_region[r], min(args.per_region, len(by_region[r])), replace=False)]
for q in ids:
    v = queries[q]
    img = cv2.imread(v["image"])
    h, w = img.shape[:2]
    sat = maps[v["region"]].crop(v["gt_lat"], v["gt_lon"], w * v["gsd_m"], h * v["gsd_m"], v["gsd_m"])
    sat = cv2.resize(sat, (w, h))
    both = np.hstack([img, np.full((h, 6, 3), 255, np.uint8), cv2.cvtColor(sat, cv2.COLOR_RGB2BGR)])
    z = max(1, int(np.ceil(450 / h)))  # small queries (1 m/px thermal) are enlarged so they can be judged by eye
    both = cv2.resize(both, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    cv2.putText(both, f"{q} region {v['region']} h={v['altitude_m']:.0f}m heading={v['heading_deg']}  [query | satellite]",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imwrite(os.path.join(args.out_dir, f"{q}.png"), both)
    print("saved", os.path.join(args.out_dir, f"{q}.png"))
