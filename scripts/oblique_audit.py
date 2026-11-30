"""CPU audit of Thermal-Oblique before any matching (data/raw/thermal_oblique from scripts/fetch_oblique.py --csv): scenes by place / day-night / path / nominal height / nominal pitch with frame counts,
what the CSV fields really contain (nominal vs recorded height and pitch, roll, yaw), the camera positions against the Changsha ref.tif extent and against our 400 Thermal-UAV queries.

  python scripts/oblique_audit.py [--root data/raw/thermal_oblique] [--out runs/oblique/audit.json]
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from nadir import thermal
from nadir.geo import geodesic_m

SEQ = re.compile(r"(Urban|Rural)_(Day|Night)_(Straight|Curve|Orbit)_H(\d+)_P(\d+)_S(\d+)")


def load(root):
    seqs = {}
    base = Path(root) / "data/Thermal-Oblique/test/changsha"
    for d in sorted(base.iterdir()):
        m = SEQ.fullmatch(d.name)
        rows = list(csv.DictReader(open(d / "Thermal_info.csv")))
        a = {k: np.array([float(r[k]) for r in rows]) for k in ("lat", "lon", "rel_height", "abs_height", "pitch", "roll", "yaw", "TargetLatitude", "TargetLongitude")}
        seqs[d.name] = dict(place=m[1], tod=m[2], path=m[3], H=int(m[4]), P=int(m[5]), S=int(m[6]), n=len(rows), rows=rows, **a)
    return seqs


def table(seqs, key):
    c = defaultdict(lambda: [0, 0])
    for s in seqs.values():
        k = key(s)
        c[k][0] += 1
        c[k][1] += s["n"]
    return {k: tuple(v) for k, v in sorted(c.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/thermal_oblique")
    ap.add_argument("--map-root", default="data/raw/thermal_uav")
    ap.add_argument("--out", default="runs/oblique/audit.json")
    a = ap.parse_args()
    seqs = load(a.root)
    n = sum(s["n"] for s in seqs.values())
    print(f"{len(seqs)} sequences, {n} frames")
    rep = dict(n_sequences=len(seqs), n_frames=n)
    for name, key in (("place", lambda s: s["place"]), ("day/night", lambda s: s["tod"]), ("path", lambda s: s["path"]), ("nominal height", lambda s: s["H"]), ("nominal pitch", lambda s: s["P"]),
                      ("place x day/night", lambda s: (s["place"], s["tod"])), ("height x pitch", lambda s: (s["H"], s["P"])), ("day/night x height", lambda s: (s["tod"], s["H"]))):
        t = table(seqs, key)
        print(f"\nby {name} (sequences, frames):")
        for k, (ns, nf) in t.items():
            print(f"  {str(k):<22}{ns:>4}{nf:>8}")
        rep["by " + name] = {str(k): v for k, v in t.items()}

    print("\nCSV fields, all frames:")
    cat = lambda k: np.concatenate([s[k] for s in seqs.values()])
    for k in ("rel_height", "abs_height", "pitch", "roll", "yaw", "TargetLatitude", "TargetLongitude"):
        v = cat(k)
        print(f"  {k:<15} min {v.min():10.3f}  p50 {np.median(v):10.3f}  max {v.max():10.3f}  distinct {len(np.unique(v))}")
    print("  roll values:", dict(Counter(np.round(cat('roll'), 1).tolist()).most_common(6)))
    print("  Target lat/lon all zero:", bool((cat("TargetLatitude") == 0).all() and (cat("TargetLongitude") == 0).all()))

    print("\nnominal vs recorded (per sequence):")
    dh = np.array([s["rel_height"].mean() - s["H"] for s in seqs.values()])
    dp = np.array([s["pitch"].mean() + s["P"] for s in seqs.values()])
    print(f"  mean rel_height - H: p5 {np.percentile(dh, 5):.1f}  p50 {np.median(dh):.1f}  p95 {np.percentile(dh, 95):.1f} m;  mean pitch + P: p5 {np.percentile(dp, 5):.2f}  p50 {np.median(dp):.2f}  p95 {np.percentile(dp, 95):.2f} deg")
    print(f"  pitch range per sequence (max - min): p50 {np.median([np.ptp(s['pitch']) for s in seqs.values()]):.2f}, max {max(np.ptp(s['pitch']) for s in seqs.values()):.2f} deg; yaw range (circular) see paths:")
    for path in ("Straight", "Curve", "Orbit"):
        ss = [s for s in seqs.values() if s["path"] == path]
        yr = [np.ptp(np.unwrap(np.radians(s["yaw"]))) * 180 / np.pi for s in ss]
        print(f"    {path:<9} yaw span p50 {np.median(yr):6.1f} deg, max {np.max(yr):6.1f}; frames/sequence p50 {int(np.median([s['n'] for s in ss]))}")
    ts = [np.array([np.datetime64(r["date"]) for r in s["rows"]]) for s in seqs.values()]
    dt = np.concatenate([np.diff(t).astype("timedelta64[ms]").astype(float) / 1000 for t in ts])
    sp = []
    for s in seqs.values():
        d = geodesic_m(s["lat"][:-1], s["lon"][:-1], s["lat"][1:], s["lon"][1:])
        sp.append(np.asarray(d))
    sp = np.concatenate(sp)
    print(f"  consecutive frames: dt p50 {np.median(dt):.2f} s, distance p50 {np.median(sp):.1f} m (p5 {np.percentile(sp, 5):.1f}, p95 {np.percentile(sp, 95):.1f})")

    # positions against the map and the Thermal-UAV queries
    m = thermal.ThermalMap(a.map_root, "changsha")
    lat, lon = cat("lat"), cat("lon")
    inside = np.array([m.contains(la, lo) for la, lo in zip(lat, lon)])
    print(f"\ncamera positions inside the ref.tif extent: {inside.sum()} / {len(lat)} ({inside.mean():.1%}); lat {lat.min():.4f}..{lat.max():.4f}, lon {lon.min():.4f}..{lon.max():.4f}")
    per = {k: float(np.mean([m.contains(la, lo) for la, lo in zip(s["lat"], s["lon"])])) for k, s in seqs.items()}
    print(f"  sequences fully inside: {sum(v == 1 for v in per.values())} / {len(per)}; partly: {sum(0 < v < 1 for v in per.values())}; outside: {sum(v == 0 for v in per.values())}")
    q = {}
    for f in ("benchmark_data/queries_ir_small.json", "benchmark_data/queries_ir_heldout.json"):
        q.update(json.load(open(f)))
    qlat = np.array([v["gt_lat"] for v in q.values()])
    qlon = np.array([v["gt_lon"] for v in q.values()])
    idx = np.arange(0, len(lat), 5)
    dmin = np.array([np.min(np.asarray(geodesic_m(lat[i], lon[i], qlat, qlon))) for i in idx])
    print(f"\nnearest of our {len(q)} Thermal-UAV query positions, per 5th oblique frame ({len(idx)}): p10 {np.percentile(dmin, 10):.0f}  p50 {np.median(dmin):.0f}  p90 {np.percentile(dmin, 90):.0f} m; within 150 m: {(dmin <= 150).mean():.1%}, within 600 m: {(dmin <= 600).mean():.1%}")
    rep.update(inside_frames=int(inside.sum()), within150_of_uav_query=float((dmin <= 150).mean()), within600_of_uav_query=float((dmin <= 600).mean()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
