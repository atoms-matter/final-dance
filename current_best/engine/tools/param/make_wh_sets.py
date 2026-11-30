"""Wrong-height eval sets: each row's alt x M (what the pipeline sees), the true height kept in alt_true (what run_local scores with).

  python tools/param/make_wh_sets.py /scratch/yashm.iitp/full_v/eval/sets dev2 d1raw --mult 0.8 1.25

Writes <sets>/<set>_hNNN/{metadata.csv, set.json, images -> <set>/images}. One multiplier for every row of a set, so the sign is known
(below 1: the UAV is higher than it says, the map crop is too small). Doc 26 of how_high_am_i: the injection must change alt, not h_mult.
"""
import argparse
import csv
import json
import os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("sets", nargs="+")
ap.add_argument("--mult", nargs="+", type=float, default=[0.8, 1.25])
a = ap.parse_args()
for s in a.sets:
    src = Path(a.root) / s
    rows = list(csv.DictReader(open(src / "metadata.csv")))
    for m in a.mult:
        dst = Path(a.root) / f"{s}_h{round(m * 100):03d}"
        dst.mkdir(exist_ok=True)
        with open(dst / "metadata.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["alt_true"])
            w.writeheader()
            for r in rows:
                w.writerow(dict(r, alt=f"{float(r['alt']) * m:.6f}", alt_true=r["alt"]))
        sj = json.load(open(src / "set.json"))
        sj.update(group=f"{sj.get('group', s)}, alt x {m} (wrong height, test only)", alt_mult=m)
        json.dump(sj, open(dst / "set.json", "w"), indent=1)
        if not (dst / "images").exists():
            os.symlink((src / "images").resolve(), dst / "images")
        print(dst, len(rows), "rows")
