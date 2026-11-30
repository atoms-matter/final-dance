"""PASS / FAIL for check3.sbatch's three runs. python tools/param/check3.py <eval dir>"""
import csv, json, math, sys
from pathlib import Path
from pyproj import Transformer

ev = Path(sys.argv[1])
res = ev / "results"


def rows(tag, s, mode):
    return [json.loads(l) for l in open(res / tag / f"{s}_{mode}.jsonl") if l.strip()]


def utm(lat, lon):     # the maps are in the UTM zone of the truth (nadirx/fine.py utm_lon0)
    return Transformer.from_crs(4326, (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1, always_xy=True).transform(lon, lat)


ok = True
meta = {r["filename"]: r for r in csv.DictReader(open(ev / "sets" / "d1raw" / "metadata.csv"))}
for x in rows("check3_masked", "d1raw", "exact"):     # A1
    m = meta[x["filename"]]
    tx, ty = utm(float(m["lat_gtruth"]), float(m["lon_gtruth"]))
    near = min((math.hypot(a - tx, b - ty) for a, b in x["debug"]["coarse"]["q1"]), default=float("inf"))
    good = x["debug"].get("masked") is True and near > 1000 and x["status"] != "match"
    ok &= good
    print(f"A1 {'PASS' if good else 'FAIL'} {x['filename'][:12]} dropped {x['debug'].get('masked_dropped')} nearest Q1 spot {near:.0f} m "
          f"status {x['status']} ({x['why']}) fine candidates logged {len((x['debug'].get('fine') or {}).get('candidates') or [])}")
for x in rows("check3_coarse", "20231012t161514_BrazoriaTX", "exact"):     # C3
    c = x["debug"]["coarse"]
    good = bool(c.get("lists")) and bool(c.get("reported")) and "fine" not in x["debug"]
    ok &= good
    print(f"C3 {'PASS' if good else 'FAIL'} {x['filename'][-12:]} lists {sorted(c.get('lists') or {})} sweep {len(c.get('sweep') or [])} "
          f"reported {len(c.get('reported') or [])} z {c.get('z')}")
for x in rows("check3_tune", "d1raw", "wrong"):     # A4
    d = x["debug"]
    good = bool(d.get("shadow")) and abs(x["seconds"] - d["t_total"]) < 1e-6
    ok &= good
    print(f"A4 {'PASS' if good else 'FAIL'} {x['filename'][:12]} seconds {x['seconds']:.1f} t_total {d['t_total']:.1f} shadow {sorted(d.get('shadow') or {})}")
print("ALL PASS" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
