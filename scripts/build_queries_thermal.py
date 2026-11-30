"""Thermal-UAV test split -> benchmark_data/queries_ir.json (+ queries_ir_small.json) + preprocessed IR query images.

Per image (same recipe as build_queries_visloc.py): scale to --gsd metres/pixel, rotate north-up, prior = random point
within 5 km of the truth, written as grey PNG. Region = "thermal_<place>" (city1 / village1; day and night share it).
  * Position: lat/lon in the metadata (drone position; pitch is always -90 = nadir, so it is the image centre = ground truth).
  * Rotation: counter-clockwise by -yaw (yaw = heading in degrees, like Phi1 in VisLoc). Convention NOT measured
    against the map: check with scripts/check_queries.py.
  * Scale: native gsd = 2 * agl * tan(fov / 2) / image_width with fov = the metadata `fov` (35.4 deg) and agl = `rel_height`.
    ASSUMPTIONS: (1) `fov` is the horizontal FOV (1280 px / (2 tan 17.7 deg) = 2005 px focal length, the same f the
    old bench used); (2) rel_height is height above ground (abs_height is constant per flight while rel_height varies,
    so it looks terrain-relative; not documented). The metadata `roll`=180 is constant and ignored.
Usable = image readable, ground truth inside the reference map. --gsd must equal the --gsd used to build the tiles.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from build_queries_visloc import make_small, preprocess, summary
from nadir import io as nio
from nadir import thermal
from nadir.geo import random_point_within


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/thermal_uav")
    ap.add_argument("--gsd", type=float, default=1.0, help="metres/pixel of the preprocessed query (= tile gsd)")
    ap.add_argument("--out-json", default="benchmark_data/queries_ir.json")
    ap.add_argument("--out-dir", default="benchmark_data/queries_ir")
    ap.add_argument("--small-json", default="benchmark_data/queries_ir_small.json")
    ap.add_argument("--small-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    sat = thermal.ThermalMap(args.root)
    queries, skipped = {}, 0
    new_id = nio.id_counter(queries, "ir_", 4)
    os.makedirs(args.out_dir, exist_ok=True)
    for r in thermal.load_test(args.root):
        img = cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE)
        if img is None or not sat.contains(r["lat"], r["lon"]):
            skipped += 1
            continue
        qid = new_id()
        path = os.path.join(args.out_dir, f"{qid}.png")
        cv2.imwrite(path, preprocess(img, r["rel_height"], r["yaw"], args.gsd, r["fov"]))
        plat, plon = random_point_within(r["lat"], r["lon"], 5000, rng)
        queries[qid] = dict(image=path, modality="IR", gt_lat=r["lat"], gt_lon=r["lon"], prior_lat=float(plat), prior_lon=float(plon),
                            altitude_m=r["rel_height"], heading_deg=r["yaw"], gsd_m=args.gsd, region=thermal.region_of(r["scene"]), **thermal.camera_fields(r))
    nio.save_json(queries, args.out_json)
    small = make_small(queries, args.small_n, np.random.default_rng(args.seed))
    nio.save_json(small, args.small_json)
    print(f"skipped {skipped} unusable images")
    summary(queries, args.out_json)
    summary(small, args.small_json)


if __name__ == "__main__":
    main()
