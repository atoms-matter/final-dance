"""A truth-free input folder for nadir.run from the frozen Thermal-Oblique test set (scripts/oblique_testset.py): <out>/queries.json (name, image = a symlink to the frame, the assumed camera, the
raw CSV attitude, rel_height as both heights, the seeded 5 km prior) and <out>/gt.json (drone position + true attitude fields, for scoring only). No sequence information is written.

  python scripts/oblique_manifest.py --testset runs/oblique/testset.json --out data/oblique_e2e [--limit N]
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nadir import io as nio
from nadir import oblique as OB


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testset", default="runs/oblique/testset.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    frames = nio.load_json(a.testset)
    frames = frames[:a.limit] if a.limit else frames
    rows, gt = [], {}
    for i, f in enumerate(frames):
        name = f"obl{i:03d}"
        link = out / "images" / f"{name}.jpg"
        if not link.exists():
            os.symlink(os.path.abspath(f["path"]), link)
        rows.append(dict(OB.record(f["row"], name, (f["prior_lat"], f["prior_lon"])), image=f"images/{name}.jpg"))
        gt[name] = dict(gt_lat=float(f["row"]["lat"]), gt_lon=float(f["row"]["lon"]), frame=f["name"], H=f["H"], P=f["P"], tod=f["tod"], place=f["place"], track=f["track"])
    nio.save_json(rows, out / "queries.json")
    nio.save_json(gt, out / "gt.json")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
