"""Fix the Thermal-Oblique attitude conventions on the calibration frames (runs/oblique/calib_frames.txt: 10 frames of 4 sequences that the test set excludes): the rectified window of each frame
is matched against the GPS-centred oracle crop for every (yaw offset, depression mode); the convention is chosen by the inliers and by the position error of the ray output. Intrinsics stay fixed.

  python scripts/oblique_calibrate.py [--root data/raw/thermal_oblique] [--out runs/oblique/calibration.json]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import oblique_oracle as OO
from nadir import oblique as OB
from nadir import thermal

CONVENTIONS = [OB.Convention(y, d) for d in ("abs_pitch", "complement") for y in (0.0, 90.0, 180.0, 270.0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/thermal_oblique")
    ap.add_argument("--frames", default="runs/oblique/calib_frames.txt")
    ap.add_argument("--map-root", default="data/raw/thermal_uav")
    ap.add_argument("--out", default="runs/oblique/calibration.json")
    a = ap.parse_args()
    base = Path(a.root) / "data/Thermal-Oblique/test/changsha"
    names = [l.strip() for l in open(a.frames) if l.strip()]
    mm, match = OO.load_matcher()
    tmap = thermal.ThermalMap(a.map_root, "changsha")
    rows = {}
    res = {}
    for nm in names:
        seq, fn = nm.split("/")
        if seq not in rows:
            rows[seq] = {r["filename"].split("/")[-1]: r for r in csv.DictReader(open(base / seq / "Thermal_info.csv"))}
        row = rows[seq][fn]
        native = OO.read_gray(base / seq / "Thermal" / fn)
        lat, lon = float(row["lat"]), float(row["lon"])
        crop = OO.oracle_crop(tmap, lat, lon)
        for cv in CONVENTIONS:
            rec = OB.record(row, nm)
            r = OO.oracle_frame(mm, match, tmap, native, rec, lat, lon, cv, conditions=("b",), crop=crop)["b"]
            res.setdefault(f"{cv.yaw_offset_deg:.0f},{cv.depression}", {})[nm] = r
            print(nm, cv, r["inliers"], r.get("err_m"), flush=True)
    summ = {}
    print("\nconvention            accepted  median inliers  median err (m) of accepted")
    for k, d in res.items():
        acc = [v for v in d.values() if v["ok"]]
        summ[k] = dict(accepted=len(acc), n=len(d), median_inliers=float(np.median([v["inliers"] for v in d.values()])), median_err_m=float(np.median([v["err_m"] for v in acc])) if acc else None)
        print(f"{k:<22}{len(acc):>4}/{len(d):<4}{summ[k]['median_inliers']:>12.0f}{summ[k]['median_err_m'] if acc else float('nan'):>16.1f}")
    Path(a.out).write_text(json.dumps(dict(summary=summ, frames=res), indent=1))


if __name__ == "__main__":
    main()
