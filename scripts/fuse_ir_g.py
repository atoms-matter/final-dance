"""G fusion for IR retrieval: nested RRF(CFOG 2 m + desc, RRF(CFOG 4 m + desc + structural)).

This is the pipeline the round-9/10 dissection found best on the 2100-query Thermal-UAV set
(R@1 0.808, 5.65 pts/q; the old two-way RRF was 0.760 / 5.15). It needs four score lists over the
same candidates, all inside 5 km of the prior:

  cfog2    runs/scores_cfog_2m*.npz     (scripts/cfog_rank.py --gsd 2)
  cfog4    runs/scores_cfog_4m*.npz     (scripts/cfog_rank.py --gsd 4)
  struct   runs/scores_structural_2mzscore*.npz (scripts/structural_rank.py --gsd 2)
  desc     MegaLoc + VLAD cosine, each z-scored and summed (the cached megaloc_vlad embeddings;
           same convention as scripts/fuse_ir.py, no new embedding pass)

Then:
  B   = RRF(cfog2, desc)                 <- the old best (scripts/fuse_ir.py's RRF)
  D   = RRF(cfog4, desc, struct)
  G   = RRF(B, D)                        <- nested; the round-9 winner
  flat= weighted RRF(desc x2, cfog2, cfog4, struct), k = 60
                                          <- simplest equivalent: same numbers inside every
                                             pre-registered tolerance (round-10 Q2), one fusion
                                             pass instead of two; prefer this in new code

Only the candidate tiles within --radius-m of the prior are ranked, and the RRF rank is taken
within that candidate set (plain argsort, ties keep input order) -- identical to the Kaggle runs.

Run the score files first (each writes its runs/scores_*.npz):

  python scripts/cfog_rank.py --root data/raw/thermal_uav \
      --tiles data/tiles_ir_256/tiles.json --queries benchmark_data/queries_ir_small.json \
      --gsd 2 --tag ir_small_t256
  python scripts/cfog_rank.py --root data/raw/thermal_uav \
      --tiles data/tiles_ir_256/tiles.json --queries benchmark_data/queries_ir_small.json \
      --gsd 4 --tag ir_small_t256
  python scripts/structural_rank.py --root data/raw/thermal_uav \
      --tiles data/tiles_ir_256/tiles.json --queries benchmark_data/queries_ir_small.json \
      --gsd 2 --tag ir_small_t256
  python scripts/retrieve_ir.py --model megaloc_vlad \
      --tiles data/tiles_ir_256/tiles.json --queries benchmark_data/queries_ir_small.json \
      --hit-m 300 --tag ir_t256          # caches the MegaLoc+VLAD embeddings

  python scripts/fuse_ir_g.py --tiles data/tiles_ir_256/tiles.json \
      --queries benchmark_data/queries_ir_small.json \
      --cfog2 runs/scores_cfog_2m_ir_small_t256.npz \
      --cfog4 runs/scores_cfog_4m_ir_small_t256.npz \
      --structural runs/scores_structural_2mzscore_ir_small_t256.npz --tag ir_t256

Writes runs/retrieval_fuse_g_<tag>.json and runs/retrieval_fuse_flat_<tag>.json (top-20, the same
format as retrieve.py), runs/fuse_g_<tag>.csv, and prints R@1/5/10 overall / day / night for every
method so B, G and flat sit side by side.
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


def rrf(scores, k):
    """sum of 1/(k + rank) over the given score lists, rank 0-based (plain argsort, ties keep input order)."""
    out = 0
    for x in scores:
        r = np.empty(len(x), int)
        r[np.argsort(-x)] = np.arange(len(x))
        out = out + 1 / (k + r + 1)
    return out


def wrrf(weights, k):
    """weighted RRF: same, but each list contributes weight / (k + rank)."""
    out = 0
    for w, x in weights:
        r = np.empty(len(x), int)
        r[np.argsort(-x)] = np.arange(len(x))
        out = out + w / (k + r + 1)
    return out


def load_scores(path, tid, name):
    """(score matrix aligned to tid, query-index dict) from a scores_*.npz written by cfog_rank / structural_rank."""
    e = np.load(path)
    ti = {t: j for j, t in enumerate(e["tid"])}
    qi = {q: j for j, q in enumerate(e["qid"])}
    missing = [t for t in tid if t not in ti]
    assert not missing, f"{name}: {len(missing)} tile(s) not in {path}, e.g. {missing[:3]} (different tile set?)"
    cols = np.array([ti[t] for t in tid])
    return e["scores"][:, cols], qi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default="benchmark_data/queries_ir_small.json")
    ap.add_argument("--tiles", default="data/tiles_ir_256/tiles.json")
    ap.add_argument("--cfog2", default="runs/scores_cfog_2m_ir_small_t256.npz")
    ap.add_argument("--cfog4", default="runs/scores_cfog_4m_ir_small_t256.npz")
    ap.add_argument("--structural", default="runs/scores_structural_2mzscore_ir_small_t256.npz")
    ap.add_argument("--meta", default="data/raw/thermal_uav/metadata/test_Thermal.json")
    ap.add_argument("--radius-m", type=float, default=5000)
    ap.add_argument("--hit-m", type=float, nargs="+", default=[300])
    ap.add_argument("--rrf-k", type=float, default=60)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="ir_t256")
    args = ap.parse_args()

    queries, tiles = nio.load_queries(args.queries), nio.load_tiles(args.tiles)
    tid = [t for t in tiles if tiles[t]["region"] in {v["region"] for v in queries.values()}]
    qid = list(queries)
    T = pd.DataFrame([tiles[t] for t in tid])
    for f in (args.cfog2, args.cfog4, args.structural):
        if not os.path.exists(f):
            sys.exit(f"{f} not found: run cfog_rank.py / structural_rank.py first (see --help)")
    s2, qi2 = load_scores(args.cfog2, tid, "cfog2")
    s4, qi4 = load_scores(args.cfog4, tid, "cfog4")
    ss, qis = load_scores(args.structural, tid, "structural")
    temb, qemb, _ = retrieval_best.cached(no_model, "megaloc_vlad", list(T.image), [queries[q]["image"] for q in qid])
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    tod = ir_daynight(queries, args.meta)
    clat, clon = (T.lat_min.values + T.lat_max.values) / 2, (T.lon_min.values + T.lon_max.values) / 2

    methods = ["CFOG 2 m", "CFOG 4 m", "Structural", "MegaLoc+VLAD", "B = RRF(cfog2, desc)", "D = RRF(cfog4, desc, struct)",
               "G = RRF(B, D)", "flat desc x2"]
    rows, out = [], {"g": {}, "flat": {}}
    for i, q in enumerate(qid):
        v = queries[q]
        cand = np.flatnonzero((T.region.values == v["region"]) &
                              (dist_to_bounds_m(v["prior_lat"], v["prior_lon"], T.lat_min.values, T.lat_max.values,
                                                T.lon_min.values, T.lon_max.values) <= args.radius_m))
        desc = sum(z(t[cand] @ x[i]) for t, x in zip(temb, qemb))          # MegaLoc + VLAD, z-scored and summed
        c2, c4, st = s2[qi2[q]][cand], s4[qi4[q]][cand], ss[qis[q]][cand]  # the three correlation rankers
        B = rrf([c2, desc], args.rrf_k)
        D = rrf([c4, desc, st], args.rrf_k)
        G = rrf([B, D], args.rrf_k)
        flat = wrrf([(2, desc), (1, c2), (1, c4), (1, st)], args.rrf_k)
        o_g, o_f = np.argsort(-G), np.argsort(-flat)
        out["g"][q] = [dict(tile=tid[cand[j]], score=float(G[j])) for j in o_g[:args.topk]]
        out["flat"][q] = [dict(tile=tid[cand[j]], score=float(flat[j])) for j in o_f[:args.topk]]
        m_lat, m_lon = meters_per_deg(v["gt_lat"])
        d = np.hypot((clat[cand] - v["gt_lat"]) * m_lat, (clon[cand] - v["gt_lon"]) * m_lon)
        orders = dict(zip(methods, [np.argsort(-x) for x in (c2, c4, st, desc, B, D, G, flat)]))
        for r in args.hit_m:
            hit = {m: {k: bool((d[o[:k]] <= r).any()) for k in KS} for m, o in orders.items()}
            for m in methods:
                rows.append(dict(method=m, hit_m=r, tod=tod.get(q, "?"), **{f"R@{k}": hit[m][k] for k in KS}))
    for name in ("g", "flat"):
        nio.save_json(out[name], os.path.join(args.runs, f"retrieval_fuse_{name}_{args.tag}.json"))
    df = pd.DataFrame(rows)
    res = []
    for (m, r), g in df.groupby(["method", "hit_m"], sort=False):
        for t, gg in [("all", g)] + list(g.groupby("tod")):
            res.append(dict(method=m, hit_m=r, subset=t, n=len(gg), **{f"R@{k}": gg[f"R@{k}"].mean() for k in KS}))
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(args.runs, f"fuse_g_{args.tag}.csv"), index=False)
    pd.options.display.float_format = "{:.3f}".format
    for r in args.hit_m:
        print(f"\nhit radius {r:g} m")
        print(res[res.hit_m == r].pivot_table(index="method", columns="subset", values=[f"R@{k}" for k in KS], sort=False)
              .reorder_levels([1, 0], axis=1).sort_index(axis=1, level=0, sort_remaining=False).to_string())


if __name__ == "__main__":
    main()
