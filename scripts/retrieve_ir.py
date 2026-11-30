"""IR coarse retrieval comparison: queries + tiles -> runs/retrieval_<name>.json (same format as retrieve.py, so match_edm.py can read it),
R@1/5/10 overall / day / night / per region, seconds per query and peak GPU memory. Embeddings are cached by image path (runs/emb_cache,
nadir/retrieval_best.py cached()).

  --model megaloc_vlad  MegaLoc + one-seed DINOv2-B VLAD (the default retriever of nadir/retrieval.py), no CFOG
  --model best          MegaLoc + 3-seed DINOv2-B VLAD + DINOv3-L VLAD + CFOG scores (main's best EO retriever; nadir/retrieval_best.py)
Scoring as in retrieve.py: candidates = tiles of the query's region within --radius-m of its prior; z-scored cosine scores summed (+ the CFOG
z-scored scores for --model best); hit@K = one of the top K tile boxes holds the ground truth. Day/night from the Thermal-UAV metadata.

  python scripts/cfog_rank.py --root data/raw/thermal_uav --tiles data/tiles_ir/tiles.json --queries benchmark_data/queries_ir_small.json --tag ir_small
  python scripts/retrieve_ir.py --model megaloc_vlad --queries benchmark_data/queries_ir_small.json --tiles data/tiles_ir/tiles.json
  python scripts/retrieve_ir.py --model best --queries benchmark_data/queries_ir_small.json --tiles data/tiles_ir/tiles.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from evaluate import ir_daynight
from nadir import io as nio
from nadir import retrieval, retrieval_best
from nadir.geo import dist_to_bounds_m, meters_per_deg

KS = (1, 5, 10)
MODELS = {"megaloc_vlad": (lambda: retrieval.MODELS["megaloc_vlad"], []),
          "best": (retrieval_best.megaloc_vlad_v3, ["runs/scores_cfog_4m_ir_small.npz"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="megaloc_vlad", choices=list(MODELS))
    ap.add_argument("--queries", default="benchmark_data/queries_ir_small.json")
    ap.add_argument("--tiles", default="data/tiles_ir/tiles.json")
    ap.add_argument("--meta", default="data/raw/thermal_uav/metadata/test_Thermal.json")
    ap.add_argument("--radius-m", type=float, default=5000)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--extra-scores", nargs="*", help="scores_*.npz (scores, tid, qid) to z-score and add; default per model, none for megaloc_vlad")
    ap.add_argument("--tag", default="ir")
    ap.add_argument("--hit-m", type=float, default=0, help="hit = the tile centre is within this many metres of the ground truth (default 0: the tile box holds it)")
    args = ap.parse_args()
    factory, extra_default = MODELS[args.model]
    extra_files = extra_default if args.extra_scores is None else args.extra_scores
    for f in extra_files:
        if not os.path.exists(f):
            sys.exit(f"{f} not found: run scripts/cfog_rank.py first (see --help)")

    queries, tiles = nio.load_queries(args.queries), nio.load_tiles(args.tiles)
    tid = [t for t in tiles if tiles[t]["region"] in {v["region"] for v in queries.values()}]
    qid = list(queries)
    T = pd.DataFrame([tiles[t] for t in tid])
    name = f"{args.model}_{args.tag}"
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    temb, qemb, info = retrieval_best.cached(factory(), args.model, list(T.image), [queries[q]["image"] for q in qid], batch=args.batch)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0

    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    extra = []
    for f in extra_files:
        e = np.load(f)
        qi, ti = {q: k for k, q in enumerate(e["qid"])}, {t: k for k, t in enumerate(e["tid"])}
        cols = np.array([ti.get(t, -1) for t in tid])
        extra.append((np.where(cols >= 0, e["scores"][:, cols], np.nan), qi))
    tod = ir_daynight(queries, args.meta)
    t0 = time.perf_counter()
    out, rows = {}, []
    for i, q in enumerate(qid):
        v = queries[q]
        cand = np.flatnonzero((T.region.values == v["region"]) &
                              (dist_to_bounds_m(v["prior_lat"], v["prior_lon"], T.lat_min.values, T.lat_max.values,
                                                T.lon_min.values, T.lon_max.values) <= args.radius_m))
        s = [t[cand] @ e[i] for t, e in zip(temb, qemb)]
        s = s[0] if len(s) == 1 and not extra else sum(map(z, s))
        for S, qi in extra:
            assert q in qi and not np.isnan(S[qi[q]][cand]).any(), f"extra scores miss candidate tiles of {q}"
            s = s + z(S[qi[q]][cand])
        order = np.argsort(-s)[:args.topk]
        out[q] = [dict(tile=tid[j], score=float(x)) for j, x in zip(cand[order], s[order])]
        if args.hit_m:
            m_lat, m_lon = meters_per_deg(v["gt_lat"])
            pos = np.hypot(((T.lat_min.values + T.lat_max.values) / 2 - v["gt_lat"]) * m_lat, ((T.lon_min.values + T.lon_max.values) / 2 - v["gt_lon"]) * m_lon) <= args.hit_m
        else:
            pos = ((T.lat_min.values <= v["gt_lat"]) & (v["gt_lat"] <= T.lat_max.values) & (T.lon_min.values <= v["gt_lon"]) & (v["gt_lon"] <= T.lon_max.values))
        rows.append(dict(region=v["region"], tod=tod.get(q, "?"), n_cand=len(cand), reachable=bool(pos[cand].any()),
                         **{f"R@{k}": bool(pos[cand[order[:k]]].any()) for k in KS}))
    fuse_s = time.perf_counter() - t0
    os.makedirs(args.runs, exist_ok=True)
    nio.save_json(out, os.path.join(args.runs, f"retrieval_{name}.json"))

    df = pd.DataFrame(rows)
    pd.options.display.float_format = "{:.3f}".format
    tab = pd.concat([df.drop(columns=["region", "tod"]).mean().to_frame("all").T] +
                    [g.drop(columns=["region", "tod"]).mean().to_frame(k).T for k, g in df.groupby("tod")] +
                    [g.drop(columns=["region", "tod"]).mean().to_frame(k).T for k, g in df.groupby("region")])
    tab.insert(0, "n", [len(df)] + [len(g) for _, g in df.groupby("tod")] + [len(g) for _, g in df.groupby("region")])
    print(tab.to_string())
    stats = dict(model=args.model, n_queries=len(qid), n_unique_tiles=len(set(T.image)), cache_hit=info["hit"], tile_embed_s=info["tile_s"],
                 query_embed_s_per_query=info["query_s"] / len(qid), fuse_s_per_query=fuse_s / len(qid), peak_gpu_gib=peak,
                 **{f"R@{k}": float(df[f"R@{k}"].mean()) for k in KS},
                 **{f"R@{k}_{t}": float(g[f"R@{k}"].mean()) for t, g in df.groupby("tod") for k in KS})
    json.dump(stats, open(os.path.join(args.runs, f"retrieval_{name}.stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
