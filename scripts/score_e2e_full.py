"""Official score of the four full ./run outputs (runs/e2e_full/<set>_<mode>.csv, made by scripts/run_e2e_all.sh) per run and pooled: accuracy, answered, no match, wrong (> 8 sigma),
error p50 / p95 of the answered, seconds per image (mean, max, incl. retrieval; startup separately). Sigma from the query's native focal length and take-off height (nadir.scoring), error = WGS84 geodesic.

  python scripts/score_e2e_full.py [--dir runs/e2e_full] [--json out.json]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from nadir import scoring
from nadir.geo import geodesic_m

RUNS = [("small", "prior"), ("small", "noprior"), ("heldout", "prior"), ("heldout", "noprior")]


def one(setname, mode, d):
    inp = Path(f"data/ir_e2e_{setname}")
    man = {r["name"]: r for r in json.loads((inp / "queries.json").read_text())}
    gt = json.loads((inp / "gt.json").read_text())
    out = Path(d) / f"{setname}_{mode}.csv"
    rows = list(csv.DictReader(open(out)))
    tj = json.loads(Path(str(out) + ".timing.json").read_text())
    err, sig, ans = [], [], []
    for r in rows:
        sig.append(scoring.query_sigma(man[r["name"]]))
        ok = r["status"] == "matched"
        ans.append(ok)
        err.append(float(geodesic_m(float(r["latitude"]), float(r["longitude"]), gt[r["name"]]["gt_lat"], gt[r["name"]]["gt_lon"])) if ok else np.nan)
    secs = [x["inference_s"] for x in tj["rows"]]
    late = sum(1 for x in tj["rows"] if x["reason"] != "completed")
    return dict(name=f"{setname}, {mode}", err=np.array(err), sig=np.array(sig), ans=np.array(ans), secs=np.array(secs), late=late,
                startup=sum(e["startup_s"] for e in tj["startup_events"]))


def summarise(name, err, sig, ans, secs, late, startup=None):
    pts = np.where(ans, scoring.official_points(np.where(ans, err, 0), sig), 0)
    e = err[ans]
    return dict(run=name, images=len(ans), accuracy=float(pts.sum() / (10 * len(ans))), answered=int(ans.sum()), no_match=int((~ans).sum()), wrong_gt_8sigma=int((ans & (err > 8 * sig)).sum()),
                deadline_hits=int(late), err_p50=float(np.percentile(e, 50)), err_p95=float(np.percentile(e, 95)), s_mean=float(secs.mean()), s_max=float(secs.max()), startup_s=startup)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="runs/e2e_full")
    ap.add_argument("--json")
    a = ap.parse_args()
    parts = [one(s, m, a.dir) for s, m in RUNS]
    table = [summarise(p["name"], p["err"], p["sig"], p["ans"], p["secs"], p["late"], p["startup"]) for p in parts]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    table.append(summarise("pooled", cat("err"), cat("sig"), cat("ans"), cat("secs"), sum(p["late"] for p in parts)))
    print(f"{'run':<18}{'imgs':>5}{'acc':>8}{'ans':>5}{'noM':>5}{'wrong':>6}{'late':>5}{'p50 m':>7}{'p95 m':>7}{'s/img':>7}{'max s':>7}{'startup':>8}")
    for t in table:
        print(f"{t['run']:<18}{t['images']:>5}{t['accuracy']:>8.4f}{t['answered']:>5}{t['no_match']:>5}{t['wrong_gt_8sigma']:>6}{t['deadline_hits']:>5}{t['err_p50']:>7.1f}{t['err_p95']:>7.1f}"
              f"{t['s_mean']:>7.2f}{t['s_max']:>7.1f}{'' if t['startup_s'] is None else format(t['startup_s'], '.0f'):>8}")
    if a.json:
        Path(a.json).write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
