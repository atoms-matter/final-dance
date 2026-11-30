"""Freeze the Thermal-Oblique test set: single frames, stratified over height x pitch x day/night (18 cells), SEQ_PER_CELL sequences per cell, one frame per sequence (frames of different sequences are
>= 150 m apart, checked), first / last 5 frames of a sequence skipped, the calibration sequences excluded. Seeded; also draws each frame's prior (a random point within 5 km of the true position).

  python scripts/oblique_testset.py [--root data/raw/thermal_oblique] [--out runs/oblique/testset.json] [--frames-txt runs/oblique/test_frames.txt]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import oblique_audit as OA
from nadir.geo import geodesic_m, offset_latlon

SEQ_PER_CELL, MIN_SPACING_M, EDGE, PRIOR_R_M, SEED = 9, 150.0, 5, 5000.0, 20261027


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/thermal_oblique")
    ap.add_argument("--calib", default="runs/oblique/calib_frames.txt")
    ap.add_argument("--out", default="runs/oblique/testset.json")
    ap.add_argument("--frames-txt", default="runs/oblique/test_frames.txt")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--seq-per-cell", type=int, default=SEQ_PER_CELL)
    ap.add_argument("--exclude-frames-txt", help="also exclude the sequences of this frames file (an extra set disjoint from the frozen one)")
    a = ap.parse_args()
    seqs = OA.load(a.root)
    excl = {l.split("/")[0] for l in open(a.calib) if l.strip()}
    if a.exclude_frames_txt:
        excl |= {l.split("/")[0] for l in open(a.exclude_frames_txt) if l.strip()}
    rng = np.random.default_rng(a.seed)
    cells = defaultdict(list)
    for k, s in seqs.items():
        if k not in excl:
            cells[(s["H"], s["P"], s["tod"])].append(k)
    frames = []
    for cell in sorted(cells):
        names = sorted(cells[cell])
        got = 0
        for k in rng.permutation(names):
            if got == a.seq_per_cell:
                break
            s = seqs[k]
            for i in rng.permutation(np.arange(EDGE, s["n"] - EDGE))[:60]:  # a frame >= MIN_SPACING_M from every frame already chosen (flights of different sequences overlap)
                if all(geodesic_m(s["lat"][i], s["lon"][i], float(f["row"]["lat"]), float(f["row"]["lon"])) >= MIN_SPACING_M for f in frames):
                    break
            else:
                continue
            row = s["rows"][i]
            fn = row["filename"].split("/")[-1]
            r, th = PRIOR_R_M * np.sqrt(rng.random()), rng.random() * 2 * np.pi
            plat, plon = offset_latlon(float(row["lat"]), float(row["lon"]), r * np.cos(th), r * np.sin(th))
            frames.append(dict(name=f"{k}/{fn}", path=str(Path(a.root) / "data/Thermal-Oblique/test/changsha" / k / "Thermal" / fn), sequence=k, index=int(i), place=s["place"], tod=s["tod"], track=s["path"],
                               H=s["H"], P=s["P"], row=row, prior_lat=float(plat), prior_lon=float(plon)))
            got += 1
        if got < a.seq_per_cell:
            print("cell", cell, "only", got)
    lat = np.array([float(f["row"]["lat"]) for f in frames])
    lon = np.array([float(f["row"]["lon"]) for f in frames])
    d = np.array([[geodesic_m(lat[i], lon[i], lat[j], lon[j]) for j in range(len(frames))] for i in range(len(frames))]) + np.eye(len(frames)) * 1e9
    print(len(frames), "frames; min pairwise distance", round(float(d.min()), 1), "m;", int((d < MIN_SPACING_M).sum() // 2), "pairs under", MIN_SPACING_M, "m")
    Path(a.out).write_text(json.dumps(frames, indent=1))
    Path(a.frames_txt).write_text("".join(f["name"] + "\n" for f in frames))
    for key in ("H", "P", "tod", "place", "track"):
        print(key, {k: sum(f[key] == k for f in frames) for k in sorted({f[key] for f in frames})})


if __name__ == "__main__":
    main()
