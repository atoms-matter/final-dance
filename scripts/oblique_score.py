"""Score the Thermal-Oblique conditions on the frozen test set: official accuracy (sigma from the assumed intrinsics and rel_height), answered, wrong (> 8 sigma), error p50 / p95, s/image, broken
down by pitch / height / day-night; retrieval recall@5 / @20 (tile containing the true optical-axis ground point) from the ./run debug; frames list for the diagnostic images.

  python scripts/oblique_score.py --input data/oblique_e2e --oracle runs/oblique/oracle.json --run a=runs/oblique/run_a.csv b=runs/oblique/run_b.csv [--out runs/oblique/scores.json]
The (c) rows of a ./run are derived from the b run's debug (the engine logs both positions; the PnP answer replaces the ray answer, the ray stays where PnP failed): --derive-c b.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from nadir import oblique as OB
from nadir import scoring
from nadir.geo import geodesic_m, offset_latlon


def metrics(err, ans, sig, sec=None):
    pts = np.where(ans, scoring.official_points(np.where(ans, err, 0), sig), 0)
    n = len(err)
    wrong = ans & (err > 8 * sig)
    out = dict(n=n, accuracy=float(pts.sum() / (10 * n)), answered=int(ans.sum()), wrong=int(wrong.sum()),
               p50=float(np.nanpercentile(err[ans], 50)) if ans.any() else None, p95=float(np.nanpercentile(err[ans], 95)) if ans.any() else None)
    out["points"] = {k: int((ans & (scoring.official_points(np.where(ans, err, 0), sig) == v)).sum()) for k, v in (("+10", 10), ("+6", 6), ("+3", 3), ("0", 0), ("-20", -20))}
    if sec is not None:
        out["s_per_image"] = float(np.mean(sec))
    return out


def fmt(m):
    f = lambda v: "-" if v is None else f"{v:.1f}"
    return f"{m['accuracy']:.3f}  {m['answered']:>3}/{m['n']:<3} wrong {m['wrong']:>3}  p50 {f(m['p50']):>6}  p95 {f(m['p95']):>6}" + (f"  {m['s_per_image']:.1f} s" if "s_per_image" in m else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/oblique_e2e")
    ap.add_argument("--oracle")
    ap.add_argument("--run", nargs="*", default=[], help="label=csv")
    ap.add_argument("--derive-c", help="label of the run whose debug gives the (c) rows")
    ap.add_argument("--reference", default="data/ir_reference")
    ap.add_argument("--out", default="runs/oblique/scores.json")
    a = ap.parse_args()
    man = {r["name"]: r for r in json.loads((Path(a.input) / "queries.json").read_text())}
    gt = json.loads((Path(a.input) / "gt.json").read_text())
    names = list(man)
    sig = np.array([scoring.query_sigma(man[n]) for n in names])
    truth = lambda n: (gt[n]["gt_lat"], gt[n]["gt_lon"])
    conds = {}  # label -> dict(err, ans, sec, inl)
    if a.oracle:
        o = json.loads(Path(a.oracle).read_text())
        for c in [c for c in "abc" if c in next(iter(o.values()))]:
            err = np.array([o[gt[n]["frame"]][c].get("err_m", np.nan) if gt[n]["frame"] in o and "err_m" in o[gt[n]["frame"]].get(c, {}) else np.nan for n in names])
            ans = np.array([bool(gt[n]["frame"] in o and o[gt[n]["frame"]][c].get("ok") and "err_m" in o[gt[n]["frame"]][c]) for n in names])
            conds[f"oracle {c}"] = dict(err=err, ans=ans, sec=np.array([o[gt[n]["frame"]][c]["seconds"] for n in names]))
    recall = {}
    idx = json.loads((Path(a.reference) / "index" / "tiles.json").read_text())
    for item in a.run:
        label, path = item.split("=")
        rows = {r["name"]: r for r in csv.DictReader(open(path))}
        tj = json.loads(Path(path + ".timing.json").read_text())
        tim = {r["name"]: r for r in tj["rows"]}
        def get(derive_c):
            err, ans = [], []
            for n in names:
                r = rows[n]
                ok = r["status"] == "matched"
                lat, lon = (float(r["latitude"]), float(r["longitude"])) if ok else (np.nan, np.nan)
                if ok and derive_c:
                    p = ((tim[n].get("debug") or {}).get("answer") or {}).get("pnp")
                    if p:
                        lat, lon = p["lat"], p["lon"]
                ans.append(ok)
                err.append(float(geodesic_m(lat, lon, *truth(n))) if ok else np.nan)
            return np.array(err), np.array(ans)
        sec = np.array([tim[n]["inference_s"] for n in names])
        e, k = get(False)
        conds[f"run {label}"] = dict(err=e, ans=k, sec=sec)
        if a.derive_c == label:
            e, k = get(True)
            conds["run c (PnP, derived)"] = dict(err=e, ans=k, sec=sec)
            nfb = sum(1 for n in names if rows[n]["status"] == "matched" and not ((tim[n].get("debug") or {}).get("answer") or {}).get("pnp"))
            conds["run c (PnP, derived)"]["fallbacks"] = nfb
        # retrieval recall of the tile containing the true optical-axis ground point
        hit5 = hit20 = 0
        for n in names:
            rec = man[n]
            ne = OB.optical_ne(rec, OB.Convention())
            la, lo = offset_latlon(*truth(n), ne[1], ne[0])
            top = (tim[n].get("debug") or {}).get("retrieval_top") or []
            def inside(t):
                v = idx["tiles"][t]
                return v["lat_min"] <= la <= v["lat_max"] and v["lon_min"] <= lo <= v["lon_max"]
            hit5 += any(inside(t) for t in top[:5])
            hit20 += any(inside(t) for t in top[:20])
        recall[label] = dict(recall5=hit5 / len(names), recall20=hit20 / len(names))
    res = {}
    keys = {"all": lambda n: "all", "pitch": lambda n: gt[n]["P"], "height": lambda n: gt[n]["H"], "day/night": lambda n: gt[n]["tod"], "place": lambda n: gt[n]["place"]}
    for label, c in conds.items():
        res[label] = dict(all=metrics(c["err"], c["ans"], sig, c.get("sec")))
        if "fallbacks" in c:
            res[label]["pnp_fallbacks"] = c["fallbacks"]
        for kn, kf in keys.items():
            if kn == "all":
                continue
            g = np.array([kf(n) for n in names])
            res[label][kn] = {str(v): metrics(c["err"][g == v], c["ans"][g == v], sig[g == v]) for v in sorted(set(g.tolist()))}
        print(f"{label:<24}", fmt(res[label]["all"]))
    for kn in ("pitch", "height", "day/night", "place"):
        print(f"\nby {kn}")
        for label in conds:
            print(f"  {label:<24}", "  |  ".join(f"{v}: acc {res[label][kn][v]['accuracy']:.2f} ans {res[label][kn][v]['answered']}/{res[label][kn][v]['n']} p50 {res[label][kn][v]['p50'] or float('nan'):.1f}" for v in res[label][kn]))
    print("\nby pitch x height (accuracy, answered/n, p50 m)")
    P_, H_ = np.array([gt[n]["P"] for n in names]), np.array([gt[n]["H"] for n in names])
    for label in conds:
        if label.endswith(" a") or label.endswith(" a (nadir)"):
            continue
        print(" ", label)
        for p_ in (30, 35, 40):
            cells = []
            for h_ in (150, 200, 250):
                g = (P_ == p_) & (H_ == h_)
                m = metrics(conds[label]["err"][g], conds[label]["ans"][g], sig[g])
                res[label].setdefault("cells", {})[f"P{p_}_H{h_}"] = m
                cells.append(f"H{h_}: {m['accuracy']:.2f} {m['answered']}/{m['n']} p50 {m['p50'] or float('nan'):.0f}")
            print(f"    P{p_}  " + "  |  ".join(cells))
    print("\npoints distribution of the answered frames (+10 / +6 / +3 / 0 / -20)")
    for label in conds:
        print(f"  {label:<24}", res[label]["all"]["points"])
    if a.oracle:
        print("\noracle b, unanswered frames: inlier counts (urban vs rural)")
        for place in ("Urban", "Rural"):
            v = np.array([o[gt[n]["frame"]]["b"]["inliers"] for n in names if gt[n]["place"] == place and not conds["oracle b"]["ans"][names.index(n)]])
            if len(v):
                print(f"  {place}: n {len(v)}  p10/p50/p90/max {np.percentile(v, 10):.0f}/{np.percentile(v, 50):.0f}/{np.percentile(v, 90):.0f}/{v.max()}  <10: {(v < 10).mean():.0%}  10-34: {((v >= 10) & (v < 35)).mean():.0%}  >=35 (rejected by the homography check): {(v >= 35).mean():.0%}")
                res.setdefault("unanswered_inliers_oracle_b", {})[place] = dict(n=len(v), counts=v.tolist())
    print("\nretrieval recall (tile containing the true optical-axis ground point):", recall)
    Path(a.out).write_text(json.dumps(dict(conditions=res, recall=recall), indent=1))


if __name__ == "__main__":
    main()
