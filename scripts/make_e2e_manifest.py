"""A truth-free input folder for nadir.run from dev queries: <out>/queries.json (rows: name, image = a symlink to the NATIVE thermal image, camera, attitude_deg, height_takeoff_m,
height_agl_m, prior_lat / prior_lon) and <out>/gt.json (the drone positions, for scoring only, never read by the pipeline). Every --stride-th query of each query file.

  python scripts/make_e2e_manifest.py --out data/ir_e2e --stride 8
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nadir import io as nio
from nadir import thermal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--queries", nargs="+", default=["benchmark_data/queries_ir_small.json", "benchmark_data/queries_ir_heldout.json"])
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--root", default="data/raw/thermal_uav")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    recs = {(round(r["lat"], 9), round(r["lon"], 9)): r for r in thermal.load_test(a.root)}
    rows, gt = [], {}
    for f in a.queries:
        q = nio.load_queries(f)
        for name in list(q)[::a.stride]:
            v = q[name]
            r = recs[(round(v["gt_lat"], 9), round(v["gt_lon"], 9))]
            link = out / "images" / f"{name}.jpg"
            if not link.exists():
                os.symlink(os.path.abspath(r["path"]), link)
            rows.append(dict(name=name, image=f"images/{name}.jpg", camera=v["camera"], attitude_deg=v["attitude_deg"], height_takeoff_m=v["height_takeoff_m"],
                             height_agl_m=v["height_agl_m"], prior_lat=v["prior_lat"], prior_lon=v["prior_lon"]))
            gt[name] = dict(gt_lat=v["gt_lat"], gt_lon=v["gt_lon"], region=v["region"], source=Path(f).stem)
    nio.save_json(rows, out / "queries.json")
    nio.save_json(gt, out / "gt.json")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
