"""Rank fusion of CFOG and MegaLoc+VLAD on the same tiles, from scores only (no new embedding: the MegaLoc+VLAD descriptors come from the
runs/emb_cache file that scripts/retrieve_ir.py wrote for the same tile set, the CFOG scores from scripts/cfog_rank.py).

  rrf   reciprocal rank fusion, sum of 1 / (k + rank) over the two rankings (k = --rrf-k, default 60)
  fill  the CFOG top --fill-cfog tiles, then MegaLoc+VLAD's ranking skipping duplicates
  either  upper bound: R@K is a hit if CFOG or MegaLoc+VLAD has a hit in its own top K
Candidates = tiles of the query's region within --radius-m of its prior. Hit = tile centre within each --hit-m of the ground truth.
Writes runs/retrieval_<name>.json for rrf and fill (top 20, same format as retrieve.py) and runs/fuse_<tag>.csv, prints R@1/5/10 overall / day / night.

  python scripts/fuse_ir.py --tiles data/tiles_ir_256/tiles.json --cfog runs/scores_cfog_4m_ir_small_t256.npz --tag t256
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from evaluate import ir_daynight
from nadir import io as nio
from nadir import retrieval_best
from nadir.geo import dist_to_bounds_m, meters_per_deg

KS = (1, 5, 10)


def no_model(*a, **k):
    raise SystemExit("embeddings are not cached for this tile set: run scripts/retrieve_ir.py --model megaloc_vlad first")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default="benchmark_data/queries_ir_small.json")
    ap.add_argument("--tiles", default="data/tiles_ir_256/tiles.json")
    ap.add_argument("--cfog", default="runs/scores_cfog_4m_ir_small_t256.npz")
    ap.add_argument("--meta", default="data/raw/thermal_uav/metadata/test_Thermal.json")
    ap.add_argument("--radius-m", type=float, default=5000)
    ap.add_argument("--hit-m", type=float, nargs="+", default=[300, 150])
    ap.add_argument("--rrf-k", type=float, default=60)
    ap.add_argument("--fill-cfog", type=int, default=3)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="t256")
    args = ap.parse_args()

    queries, tiles = nio.load_queries(args.queries), nio.load_tiles(args.tiles)
    tid = [t for t in tiles if tiles[t]["region"] in {v["region"] for v in queries.values()}]
    qid = list(queries)
    T = pd.DataFrame([tiles[t] for t in tid])
    temb, qemb, _ = retrieval_best.cached(no_model, "megaloc_vlad", list(T.image), [queries[q]["image"] for q in qid])
    e = np.load(args.cfog)
    qi, ti = {q: k for k, q in enumerate(e["qid"])}, {t: k for k, t in enumerate(e["tid"])}
    cfog_cols = np.array([ti[t] for t in tid])
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    tod = ir_daynight(queries, args.meta)
    clat, clon = (T.lat_min.values + T.lat_max.values) / 2, (T.lon_min.values + T.lon_max.values) / 2

    methods = ["CFOG", "MegaLoc+VLAD", "RRF", f"CFOG top-{args.fill_cfog} + MegaLoc fill", "either hits (upper bound)"]
    rows, out = [], {"rrf": {}, "fill": {}}
    for i, q in enumerate(qid):
        v = queries[q]
        cand = np.flatnonzero((T.region.values == v["region"]) &
                              (dist_to_bounds_m(v["prior_lat"], v["prior_lon"], T.lat_min.values, T.lat_max.values,
                                                T.lon_min.values, T.lon_max.values) <= args.radius_m))
        s_mega = sum(z(t[cand] @ x[i]) for t, x in zip(temb, qemb))
        s_cfog = e["scores"][qi[q]][cfog_cols[cand]]
        o_c, o_m = np.argsort(-s_cfog), np.argsort(-s_mega)  # positions within cand, best first
        r_c, r_m = np.empty(len(cand), int), np.empty(len(cand), int)
        r_c[o_c], r_m[o_m] = np.arange(len(cand)), np.arange(len(cand))
        s_rrf = 1 / (args.rrf_k + r_c + 1) + 1 / (args.rrf_k + r_m + 1)
        o_r = np.argsort(-s_rrf)
        fill = list(o_c[:args.fill_cfog])
        fill += [j for j in o_m if j not in set(fill)][:args.topk - len(fill)]
        out["rrf"][q] = [dict(tile=tid[cand[j]], score=float(s_rrf[j])) for j in o_r[:args.topk]]
        out["fill"][q] = [dict(tile=tid[cand[j]], score=float(len(fill) - k)) for k, j in enumerate(fill)]
        m_lat, m_lon = meters_per_deg(v["gt_lat"])
        d = np.hypot((clat[cand] - v["gt_lat"]) * m_lat, (clon[cand] - v["gt_lon"]) * m_lon)
        orders = {methods[0]: o_c, methods[1]: o_m, methods[2]: o_r, methods[3]: np.array(fill)}
        for r in args.hit_m:
            hit = {m: {k: bool((d[o[:k]] <= r).any()) for k in KS} for m, o in orders.items()}
            hit[methods[4]] = {k: hit[methods[0]][k] or hit[methods[1]][k] for k in KS}
            for m in methods:
                rows.append(dict(method=m, hit_m=r, tod=tod.get(q, "?"), **{f"R@{k}": hit[m][k] for k in KS}))
    for name in ("rrf", "fill"):
        nio.save_json(out[name], os.path.join(args.runs, f"retrieval_fuse_{name}_{args.tag}.json"))
    df = pd.DataFrame(rows)
    res = []
    for (m, r), g in df.groupby(["method", "hit_m"], sort=False):
        for t, gg in [("all", g)] + list(g.groupby("tod")):
            res.append(dict(method=m, hit_m=r, subset=t, n=len(gg), **{f"R@{k}": gg[f"R@{k}"].mean() for k in KS}))
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(args.runs, f"fuse_{args.tag}.csv"), index=False)
    pd.options.display.float_format = "{:.3f}".format
    for r in args.hit_m:
        print(f"\nhit radius {r:g} m")
        print(res[res.hit_m == r].pivot_table(index="method", columns="subset", values=[f"R@{k}" for k in KS], sort=False)
              .reorder_levels([1, 0], axis=1).sort_index(axis=1, level=0, sort_remaining=False).to_string())


if __name__ == "__main__":
    main()
