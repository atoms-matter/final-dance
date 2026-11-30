"""Offline last-answer gate sweep (job B plan): points per set for the gate at z = 5..9 and off, from run_local.py logs. No GPU.
A frame's answer under gate g: the fine answer if fine matched (why fine / fine_proposal); else Q1 rank 1 if the flat-photo guard passed and the
sweep's z >= g; else no_match (0 points). Logs from before coarse_r1 was logged get rank 1's error from debug.coarse.q1 (map metres) with
--metadata (truth) and --map (its CRS).
  python tools/gate_sweep.py <results dir or jsonl ...> [--metadata-root <eval>/sets] [--map-of <eval>/sets/<set>/set.json maps]"""
import argparse, csv, glob, json, math, os, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_local import FAR, haversine, points

GATES = [5.0, 6.0, 7.0, 8.0, 9.0, None]     # None = rule off
FLAT_MIN = 0.926


def r1_points(r, truth, to_ll):
    d = r["debug"]
    if d.get("coarse_r1_points") is not None:
        return d["coarse_r1_points"], d.get("coarse_r1_err_m")
    q = (d.get("coarse") or {}).get("q1") or []
    if not q or truth is None or to_ll is None:
        return None, None
    lat, lon = to_ll(*q[0])
    e = haversine(lat, lon, truth[0], truth[1])
    return points(e, r["alt"], truth[2]), e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--metadata-root", help="<eval>/sets: <set>/metadata.csv (truth) and <set>/set.json (map tif) for logs without coarse_r1")
    a = ap.parse_args()
    files = [f for i in a.inputs for f in (sorted(glob.glob(os.path.join(i, "*.jsonl"))) if os.path.isdir(i) else [i])]
    tab = defaultdict(lambda: defaultdict(lambda: [0.0, 0, 0, 0]))       # set_mode -> gate -> [points, answered, wrong, frames]
    for f in files:
        name = Path(f).stem
        truth, to_ll = {}, None
        if a.metadata_root:
            sd = Path(a.metadata_root) / name.rsplit("_", 1)[0]
            if (sd / "metadata.csv").exists():
                truth = {r["filename"]: (float(r["lat_gtruth"]), float(r["lon_gtruth"]), float(r["cam_fx"])) for r in csv.DictReader(open(sd / "metadata.csv"))}
            if (sd / "set.json").exists():
                mc = Path(a.metadata_root).parent / "maps" / json.load(open(sd / "set.json"))["map"] / "config.json"     # make_eval_sets.py layout
                tif = json.load(open(mc)).get("map") if mc.exists() else None
                if tif:
                    import rasterio
                    from rasterio.warp import transform
                    crs = rasterio.open(tif).crs
                    to_ll = lambda x, y: tuple(v[0] for v in transform(crs, "EPSG:4326", [x], [y])[::-1])
        for line in open(f):
            r = json.loads(line)
            d = r["debug"]
            fine = r["why"] in ("fine", "fine_proposal")
            info = (d.get("coarse") or {}).get("info_frac")
            guard = info is None or info >= FLAT_MIN
            z = (d.get("coarse") or {}).get("z_sweep")
            cp, _ = (None, None) if fine else r1_points(r, truth.get(r["filename"]), to_ll)
            for g in GATES:
                if fine:
                    p, ans = r["points"], True
                elif g is not None and guard and z is not None and z >= g and cp is not None:
                    p, ans = cp, True
                else:
                    p, ans = 0, False
                t = tab[name][g]
                t[0] += p; t[1] += ans; t[2] += p == FAR; t[3] += 1
    print("| set_mode | " + " | ".join("off" if g is None else f"z>={g:g}" for g in GATES) + " |")
    print("|---|" + "---|" * len(GATES))
    for name in sorted(tab):
        cells = [f"{t[0] / 10 / max(1, t[3]):.4f} ({t[1]}/{t[2]}w)" for t in (tab[name][g] for g in GATES)]
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("\ncell = accuracy (answered / wrong answers beyond 8 sigma)")


if __name__ == "__main__":
    main()
