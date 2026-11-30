"""G flat retrieval (the IR default, nadir/ir_default.py): one weighted RRF, k = 60, of MegaLoc + shared-backbone VLAD (descriptor x2, z-scored cosine sums from the fp32 cache of
scripts/retrieve_shared_vlad.py), CFOG 2 m, CFOG 4 m (scripts/cfog_rank.py) and the structural ranker (scripts/structural_rank.py). Writes the top-20 retrieval json of 256 m tile ids.
--radius-m 5000 = a prior (candidates within 5 km of the query's prior point), 1e9 = no prior (every tile of the query's region).

  python scripts/retrieve_g_flat.py --queries benchmark_data/queries_ir_heldout.json --cfog4 A.npz --cfog2 B.npz --struct C.npz --out runs/retrieval_x.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from eval_g_retrieval import no_model, wrrf
from nadir import io as nio
from nadir import retrieval_best
from nadir.geo import dist_to_bounds_m


def load_scores(path, tid):
    """(score matrix aligned to tid, {query id: row}); tiles of a region without queries in the score file get the file's minimum (they are never candidates of these queries)."""
    e = np.load(path)
    ti = {t: j for j, t in enumerate(e["tid"])}
    S = e["scores"]
    out = np.full((S.shape[0], len(tid)), S.min(), np.float32)
    for k, t in enumerate(tid):
        if t in ti:
            out[:, k] = S[:, ti[t]]
    return out, {q: j for j, q in enumerate(e["qid"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--tiles", default="data/tiles_ir_256/tiles.json")
    ap.add_argument("--cfog4", required=True)
    ap.add_argument("--cfog2", required=True)
    ap.add_argument("--struct", required=True)
    ap.add_argument("--cache", default="megaloc_sharedvlad_fp32")
    ap.add_argument("--map-queries", nargs="*", default=["benchmark_data/queries_ir_small.json", "benchmark_data/queries_ir_heldout.json"],
                    help="query files whose regions define the tile set the descriptor cache was fit on")
    ap.add_argument("--radius-m", type=float, default=5000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    queries, tiles = nio.load_queries(a.queries), nio.load_tiles(a.tiles)
    regions = {v["region"] for f in a.map_queries for v in nio.load_queries(f).values()} | {v["region"] for v in queries.values()}
    tid = [t for t in tiles if tiles[t]["region"] in regions]
    T = pd.DataFrame([tiles[t] for t in tid])
    qids = list(queries)
    temb, qemb, _ = retrieval_best.cached(no_model, a.cache, list(T.image), [queries[q]["image"] for q in qids])
    (s4, i4), (s2, i2), (ss, is_) = (load_scores(f, tid) for f in (a.cfog4, a.cfog2, a.struct))
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    out = {}
    for k, q in enumerate(qids):
        v = queries[q]
        cand = np.flatnonzero((T.region.values == v["region"]) & (dist_to_bounds_m(v["prior_lat"], v["prior_lon"], T.lat_min.values, T.lat_max.values,
                                                                                 T.lon_min.values, T.lon_max.values) <= a.radius_m))
        desc = sum(z(t[cand] @ x[k]) for t, x in zip(temb, qemb))
        sc = wrrf([(2, desc), (1, s2[i2[q]][cand]), (1, s4[i4[q]][cand]), (1, ss[is_[q]][cand])], 60)
        o = np.argsort(-sc)[:20]
        out[q] = [dict(tile=tid[cand[j]], score=float(sc[j])) for j in o]
    nio.save_json(out, a.out)
    print(f"{len(out)} queries -> {a.out}")


if __name__ == "__main__":
    main()
