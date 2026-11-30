"""Official score of an output CSV of nadir.run against the dev ground truth (scripts/make_e2e_manifest.py's gt.json), and its timing.
Accuracy = points / (10 x images) with sigma from the image's take-off height and NATIVE focal length (nadir.scoring), error = WGS84 geodesic to the drone position;
answered = status matched, wrong = error > 8 sigma (-20), no_match = 0. Timing from <output>.timing.json: startup (separately) and per-image seconds incl. retrieval.

  python scripts/score_run_output.py --input data/ir_e2e --output runs/e2e_prior.csv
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    man = {r["name"]: r for r in json.loads((Path(a.input) / "queries.json").read_text())}
    gt = json.loads((Path(a.input) / "gt.json").read_text())
    rows = list(csv.DictReader(open(a.output)))
    err, sig, ans = [], [], []
    for r in rows:
        v = man[r["name"]]
        sig.append(scoring.query_sigma(v))
        ok = r["status"] == "matched"
        ans.append(ok)
        err.append(float(geodesic_m(float(r["latitude"]), float(r["longitude"]), gt[r["name"]]["gt_lat"], gt[r["name"]]["gt_lon"])) if ok else np.nan)
    err, sig, ans = np.array(err), np.array(sig), np.array(ans)
    pts = np.where(ans, scoring.official_points(np.where(ans, err, 0), sig), 0)
    out = dict(images=len(rows), accuracy=float(pts.sum() / (10 * len(rows))), answered=int(ans.sum()), no_match=int((~ans).sum()), wrong_gt_8sigma=int((ans & (err > 8 * sig)).sum()),
               band_counts={k: int((ans & (scoring.band(np.where(ans, err, 0), sig) == i)).sum()) for i, k in enumerate(scoring.BANDS)},
               error_m_p50_p95=[float(np.nanpercentile(err, 50)), float(np.nanpercentile(err, 95))] if ans.any() else None)
    tj = Path(a.output + ".timing.json")
    if tj.exists():
        t = json.loads(tj.read_text())
        s = np.array([x["inference_s"] for x in t["rows"]])
        out.update(startup_s=float(sum(e["startup_s"] for e in t["startup_events"])), s_per_image_mean=float(s.mean()), s_per_image_max=float(s.max()),
                   not_completed=[x["name"] for x in t["rows"] if x["reason"] != "completed"])
        st = {}
        for x in t["rows"]:
            for k, v in (x.get("debug") or {}).get("stages", {}).items():
                st.setdefault(k, []).append(v)
        out["stage_mean_s"] = {k: round(float(np.mean(v)), 3) for k, v in st.items()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
