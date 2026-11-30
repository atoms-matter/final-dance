"""Coarse retrieval: queries.json + tiles.json -> runs/retrieval_<model>.json (top-K tiles per query, best first) and
results/recall_<model>.csv (Recall@1/5/10/20 per region and overall).

Candidates of a query = tiles of its region whose box is within --radius-m of the prior. Score = cosine similarity of
global descriptors (nadir/retrieval.py); a model with several descriptors gets the sum of their cosine scores, each
z-scored over the query's candidates. Hit@K = one of the top K tile boxes contains the ground-truth point.
reachable = some candidate contains the truth (upper bound for any K); chance@K = expected Recall@K for random ranking.

  python scripts/retrieve.py
"""
import argparse
import os
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from nadir import io as nio
from nadir.geo import dist_to_bounds_m
from nadir.retrieval import MODELS

KS = (1, 5, 10, 20)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="megaloc_vlad", choices=list(MODELS))
    ap.add_argument("--queries", default="benchmark_data/queries.json")
    ap.add_argument("--tiles", default="data/tiles/tiles.json")
    ap.add_argument("--radius-m", type=float, default=5000)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--batch", type=int, help="embedding batch size (lower it if the GPU runs out of memory)")
    ap.add_argument("--tag", default="", help="appended to output names, e.g. t512 for a run on 512 m tiles")
    args = ap.parse_args()

    queries, tiles = nio.load_queries(args.queries), nio.load_tiles(args.tiles)
    tid = [t for t in tiles if tiles[t]["region"] in {v["region"] for v in queries.values()}]
    qid = list(queries)
    T = pd.DataFrame([tiles[t] for t in tid])
    name = args.model + (f"_{args.tag}" if args.tag else "")
    # tiles first: VLAD fits its clusters and PCA on the first call (so tile embeddings are not cached)
    kw = {"batch": args.batch} if args.batch else {}
    temb = MODELS[args.model](list(T.image), **kw)
    qemb = MODELS[args.model]([queries[q]["image"] for q in qid], **kw)
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)

    out, rows = {}, []
    for i, q in enumerate(qid):
        v = queries[q]
        cand = np.flatnonzero((T.region.values == v["region"]) &
                              (dist_to_bounds_m(v["prior_lat"], v["prior_lon"], T.lat_min.values, T.lat_max.values,
                                                T.lon_min.values, T.lon_max.values) <= args.radius_m))
        s = [t[cand] @ e[i] for t, e in zip(temb, qemb)]
        s = s[0] if len(s) == 1 else sum(map(z, s))
        order = np.argsort(-s)[:args.topk]
        top = cand[order]
        out[q] = [dict(tile=tid[j], score=float(x)) for j, x in zip(top, s[order])]  # reuse s: recomputing reorders float ties
        pos = ((T.lat_min.values <= v["gt_lat"]) & (v["gt_lat"] <= T.lat_max.values) &
               (T.lon_min.values <= v["gt_lon"]) & (v["gt_lon"] <= T.lon_max.values))
        n, p = len(cand), int(pos[cand].sum())
        row = dict(region=v["region"], n_candidates=n, reachable=p > 0)
        for k in KS:
            row[f"R@{k}"] = bool(pos[top[:k]].any())
            row[f"chance@{k}"] = 1 - comb(n - p, min(k, n)) / comb(n, min(k, n)) if n else 0.0
        rows.append(row)
    nio.save_json(out, os.path.join(args.runs, f"retrieval_{name}.json"))

    df = pd.DataFrame(rows)
    table = pd.concat([df.groupby("region").mean(), df.drop(columns="region").mean().to_frame("all").T])
    table.insert(0, "n_queries", list(df.groupby("region").size()) + [len(df)])
    os.makedirs(args.results, exist_ok=True)
    table.to_csv(os.path.join(args.results, f"recall_{name}.csv"), index_label="region")
    pd.options.display.float_format = "{:.3f}".format
    pd.options.display.width = 250
    print(table.to_string())
    print(f"\nwrote {args.runs}/retrieval_{name}.json and {args.results}/recall_{name}.csv")


if __name__ == "__main__":
    main()
