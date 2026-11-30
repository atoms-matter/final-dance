"""Re-score saved IR runs under the official sigma scoring (nadir/scoring.py), no matching. Runs: runs/match_minima_loftr__<prefix>_<set>_<mode>_s1.json (top-5) + _s2.json (fallback ranks 6-20)
(prefix ref = our default, gnested = the teammate's G; see scripts/run_ir_pipeline.py). The answer of a query is the best eligible candidate by inliers:
a top-5 candidate with >= --top5 inliers, or a fallback candidate (rank 6-20) with >= --fb inliers, with a homography that passes nadir.geo.homography_ok;
the query's error is that candidate's own answer (query centre through H). Queries whose best top-5 had < 35 inliers are the ones that got the fallback (a higher --top5
than 35 therefore has no fallback for the queries in between: a lower bound).
  report   per run and pooled: accuracy score, points/q, queries per band, no match, error percentiles (50/80/95) of the accepted answers
  sweep    accuracy / wrong (> 8 sigma) / availability on a grid of --top5 x --fb (mean of the 4 runs)

  python scripts/score_official.py report --prefix ref gnested
  python scripts/score_official.py sweep --prefix ref gnested
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
import pandas as pd

import evaluate as ev
from nadir import io as nio
from nadir import scoring
from nadir import uav_position
from nadir.geo import geodesic_m, homography_ok

SETS = {"small": "data/ir_gsd0p5/queries.json", "heldout": "data/ir_heldout_gsd0p5/queries.json"}
META = "data/raw/thermal_uav/metadata/test_Thermal.json"
TOPK = 5
RUNS = [(s, m) for s in SETS for m in ("prior", "noprior")]


def candidates(prefix, setname, mode, gt="drone", position="camera", centre=True):
    """one row per matched candidate with a valid H: query, rank, inliers, error (m) of its own answer, sigma, day/night, region, time of the query (all its candidates)."""
    tag = f"{prefix}_{setname}_{mode}"
    queries = nio.load_queries(SETS[setname])
    tiles = nio.load_tiles(f"data/ir_{tag}/tiles.json")
    tiles.update(nio.load_tiles(f"data/ir_{tag}_extra/tiles.json"))
    s1, s2 = nio.load_json(f"runs/match_minima_loftr__{tag}_s1.json"), nio.load_json(f"runs/match_minima_loftr__{tag}_s2.json")
    s3f = f"runs/match_minima_loftr__{tag}_s3.json"  # the centre fallback (one centred window per candidate), only for the queries the grid passes left unanswered
    s3 = nio.load_json(s3f) if Path(s3f).exists() and centre else {}
    run = {q: e + s2.get(q, []) + s3.get(q, []) for q, e in s1.items()}  # the raw stage files: the merged *_adaptive.json blanks the fallback candidates under 50 inliers
    tod = ev.ir_daynight(queries, META)
    target = {}
    if gt == "target":  # the image-centre ground point of the metadata instead of the drone position
        target = {(round(r["lat"], 9), round(r["lon"], 9)): (r["TargetLatitude"], r["TargetLongitude"]) for r in nio.load_json(META)}
    rows = []
    for q, entries in run.items():
        v = queries[q]
        w, h = ev.size(v["image"])
        glat, glon = target[(round(v["gt_lat"], 9), round(v["gt_lon"], 9))] if gt == "target" else (v["gt_lat"], v["gt_lon"])
        t_q = sum(e["time_s"] for e in entries)
        sig = scoring.query_sigma(v)
        rows.append(dict(set=setname, mode=mode, query=q, rank=0, inliers=-1, err=np.nan, sigma=sig, tod=tod.get(q, "?"), region=v["region"].replace("thermal_", ""), time=t_q))
        for i, e in enumerate(entries):
            if e["H"] is None:
                continue
            t = tiles[e["tile"]]
            tw, th = ev.size(t["image"])
            if not homography_ok(e["H"], w, h, tw, th):
                continue
            pos = uav_position.uav_position(e["H"], (h, w), t, (th, tw), v, position)  # the UAV position (camera) or the ground point under the image centre (centre)
            err = float(geodesic_m(pos["lat"], pos["lon"], glat, glon))
            if np.isfinite(err):
                rows.append(dict(set=setname, mode=mode, query=q, rank=i + 1, inliers=e["inliers"], err=err, sigma=sig, tod=tod.get(q, "?"),
                                 region=v["region"].replace("thermal_", ""), time=t_q))
    return pd.DataFrame(rows)


def answers(c, top5, fb):
    """per query: the best eligible candidate (its inliers, error), NaN if none."""
    ok = ((c["rank"] >= 1) & (c["rank"] <= TOPK) & (c.inliers >= top5)) | ((c["rank"] > TOPK) & (c.inliers >= fb))
    base = c[c["rank"] == 0].set_index("query")[["set", "mode", "sigma", "tod", "region", "time"]]
    best = c[ok].sort_values("inliers", ascending=False).drop_duplicates("query").set_index("query")[["inliers", "err", "rank"]]
    return base.join(best)


def score(d):
    n = len(d)
    ans = d.err.notna()
    pts = np.where(ans, scoring.points(np.where(ans, d.err, 0), d.sigma.values), 0)
    b = scoring.band(np.where(ans, d.err, 0), d.sigma.values)
    out = dict(n=n, acc=pts.sum() / (10 * n), pts_q=pts.sum() / n, avail=ans.mean())
    for i, k in enumerate(scoring.BANDS):
        out[k] = int((ans & (b == i)).sum())
    out["no match"] = int((~ans).sum())
    out["s_q"], out["s_worst"] = float(d.time.mean()), float(d.time.max())  # matching seconds per query (every matched candidate, stored times of reused pairs)
    e = d.err[ans]
    out.update({f"p{p}": float(np.percentile(e, p)) if len(e) else np.nan for p in (50, 80, 95)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["report", "sweep"])
    ap.add_argument("--prefix", nargs="+", default=["ref", "gnested"])
    ap.add_argument("--top5", type=float, default=35)
    ap.add_argument("--fb", type=float, default=50)
    ap.add_argument("--gt", choices=["drone", "target"], default="drone")
    ap.add_argument("--centre", action=argparse.BooleanOptionalAction, default=True, help="include the centre-window fallback candidates (<tag>_s3.json) where they exist")
    ap.add_argument("--position", choices=["camera", "centre"], default="camera", help="output: the UAV position (ground point minus the camera ray offset) or the old ground point under the image centre")
    a = ap.parse_args()
    pd.options.display.width = 250
    pd.options.display.float_format = "{:.3f}".format
    C = {(p, s, m): candidates(p, s, m, a.gt, a.position, a.centre) for p in a.prefix for s, m in RUNS}
    if a.cmd == "report":
        for p in a.prefix:
            rows = [dict(run=f"{s} {m}", **score(answers(C[p, s, m], a.top5, a.fb))) for s, m in RUNS]
            allq = pd.concat([answers(C[p, s, m], a.top5, a.fb) for s, m in RUNS])
            rows.append(dict(run="pooled", **score(allq)))
            print(f"== {p}: top-5 accept {a.top5:g}, fallback accept {a.fb:g}, GT = {a.gt}, output = {a.position}, centre fallback = {a.centre}")
            print(pd.DataFrame(rows).to_string(index=False))
            for key in ("tod", "region"):
                print({k: round(score(g)["acc"], 3) for k, g in allq.groupby(key)})
    else:
        rows = []
        for p in a.prefix:
            for t5 in (25, 30, 35, 40, 45, 50, 60, 80):
                for fb in (35, 40, 50, 60, 80, 1e9):
                    parts = [score(answers(C[p, s, m], t5, fb)) for s, m in RUNS]
                    rows.append(dict(retriever=p, top5=t5, fb=("none" if fb > 1e8 else fb), acc=np.mean([x["acc"] for x in parts]), wrong=sum(x[">8s"] for x in parts),
                                     avail=np.mean([x["avail"] for x in parts]), le1s=sum(x["<=1s"] for x in parts), le2s=sum(x["<=2s"] for x in parts)))
        d = pd.DataFrame(rows)
        for p in a.prefix:
            x = d[d.retriever == p]
            print(f"== {p}: accuracy score, mean of the 4 runs (rows top-5 accept, columns fallback accept)")
            print(x.pivot(index="top5", columns="fb", values="acc").to_string())
            print("wrong (> 8 sigma, of 800):")
            print(x.pivot(index="top5", columns="fb", values="wrong").to_string())
            print("best:", x.sort_values(["acc"], ascending=False).head(4)[["top5", "fb", "acc", "wrong", "avail"]].to_string(index=False))


if __name__ == "__main__":
    main()
