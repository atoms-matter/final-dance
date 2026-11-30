"""Retrieval-only comparison on the IR sets (no matching): our reference RRF(CFOG 4 m, MegaLoc + shared VLAD) against the structural / CFOG 2 m rankers and
the teammate's G fusions (scripts/fuse_ir_g.py and structural_rank.py, origin/ir-bench commit 11aa3d0, not merged), all with OUR descriptor (fp32 shared VLAD cache) so only the correlation rankers differ.
Per run (set x prior / no prior): R@1/5/10 (tile centre within 300 m) and crop5 (the ground truth lies inside a 600 m crop around one of the top-5 tile centres),
day/night split with --split. Writes the top-20 retrieval json of the requested methods (--save METHOD=path).
Needs scores_cfog_4m_*, scores_cfog_2m_*, scores_structural_2mzscore_* npz of each run (--scores-dir; names below).

  python scripts/eval_g_retrieval.py --save "ref=runs/retrieval_ref_{set}_{mode}.json" "G flat=runs/retrieval_gflat_{set}_{mode}.json"
"""
import argparse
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

QUERIES = {"small": "benchmark_data/queries_ir_small.json", "heldout": "benchmark_data/queries_ir_heldout.json"}
KS = (1, 5, 10)
METHODS = ["CFOG 4 m", "CFOG 2 m", "Structural 2 m", "MegaLoc+VLAD", "ref = RRF(cfog4, desc)", "B = RRF(cfog2, desc)", "RRF(cfog4, desc, struct)", "G nested = RRF(B, D)", "G flat"]


def rrf(scores, k):
    """sum of 1/(k + rank) over the score lists, rank 0-based (as scripts/fuse_ir_g.py of origin/ir-bench, commit 11aa3d0)."""
    out = 0
    for x in scores:
        r = np.empty(len(x), int)
        r[np.argsort(-x)] = np.arange(len(x))
        out = out + 1 / (k + r + 1)
    return out


def wrrf(weights, k):
    out = 0
    for w, x in weights:
        r = np.empty(len(x), int)
        r[np.argsort(-x)] = np.arange(len(x))
        out = out + w / (k + r + 1)
    return out


def load_scores(path, tid):
    """(score matrix aligned to tid, {query id: row}) from a scores_*.npz of cfog_rank.py / structural_rank.py."""
    e = np.load(path)
    ti = {t: j for j, t in enumerate(e["tid"])}
    return e["scores"][:, np.array([ti[t] for t in tid])], {q: j for j, q in enumerate(e["qid"])}


def no_model(*a, **k):
    raise SystemExit("descriptors not cached: run scripts/retrieve_shared_vlad.py")


def scores_file(d, kind, s, mode):
    t = "" if mode == "prior" else "_noprior"
    return {"cfog4": f"{d}/scores_cfog_4m_ir_{s}_t256{t}.npz", "cfog2": f"{d}/scores_cfog_2m_ir_{s}_t256{t}.npz",
            "struct": f"{d}/scores_structural_2mzscore_ir_{s}_t256{t}.npz"}[kind]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", default="data/tiles_ir_256/tiles.json")
    ap.add_argument("--scores-dir", default="runs/fp32")
    ap.add_argument("--cache", default="megaloc_sharedvlad_fp32")
    ap.add_argument("--crop-m", type=float, default=600)
    ap.add_argument("--hit-m", type=float, default=300)
    ap.add_argument("--save", nargs="*", default=[], help='"method=path" with {set} and {mode} in the path')
    a = ap.parse_args()
    tiles = nio.load_tiles(a.tiles)
    allq = {}
    for f in QUERIES.values():
        allq.update(nio.load_queries(f))
    tid = [t for t in tiles if tiles[t]["region"] in {v["region"] for v in allq.values()}]
    T = pd.DataFrame([tiles[t] for t in tid])
    temb, qemb_all, _ = retrieval_best.cached(no_model, a.cache, list(T.image), [v["image"] for v in allq.values()])
    qrow = {q: i for i, q in enumerate(allq)}
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    clat, clon = (T.lat_min.values + T.lat_max.values) / 2, (T.lon_min.values + T.lon_max.values) / 2
    save = {s.rsplit("=", 1)[0]: s.rsplit("=", 1)[1] for s in a.save}
    rows = []
    for s, qf in QUERIES.items():
        queries = nio.load_queries(qf)
        tod = ir_daynight(queries, "data/raw/thermal_uav/metadata/test_Thermal.json")
        for mode in ("prior", "noprior"):
            S = {k: load_scores(scores_file(a.scores_dir, k, s, mode), tid) for k in ("cfog4", "cfog2", "struct")}
            out = {m: {} for m in save}
            for q, v in queries.items():
                radius = 5000 if mode == "prior" else 1e9
                cand = np.flatnonzero((T.region.values == v["region"]) & (dist_to_bounds_m(v["prior_lat"], v["prior_lon"], T.lat_min.values, T.lat_max.values,
                                                                                         T.lon_min.values, T.lon_max.values) <= radius))
                desc = sum(z(t[cand] @ x[qrow[q]]) for t, x in zip(temb, qemb_all))
                c4, c2, st = (S[k][0][S[k][1][q]][cand] for k in ("cfog4", "cfog2", "struct"))
                B, D = rrf([c2, desc], 60), rrf([c4, desc, st], 60)
                sc = {"CFOG 4 m": c4, "CFOG 2 m": c2, "Structural 2 m": st, "MegaLoc+VLAD": desc, "ref = RRF(cfog4, desc)": rrf([c4, desc], 60), "B = RRF(cfog2, desc)": B,
                      "RRF(cfog4, desc, struct)": D, "G nested = RRF(B, D)": rrf([B, D], 60), "G flat": wrrf([(2, desc), (1, c2), (1, c4), (1, st)], 60)}
                m_lat, m_lon = meters_per_deg(v["gt_lat"])
                dy, dx = (clat[cand] - v["gt_lat"]) * m_lat, (clon[cand] - v["gt_lon"]) * m_lon
                d = np.hypot(dx, dy)
                inc = (np.abs(dx) <= a.crop_m / 2) & (np.abs(dy) <= a.crop_m / 2)
                for m, x in sc.items():
                    o = np.argsort(-x)
                    rows.append(dict(set=s, mode=mode, method=m, tod=tod.get(q, "?"), region=v["region"].replace("thermal_", ""),
                                     **{f"R@{k}": bool((d[o[:k]] <= a.hit_m).any()) for k in KS}, crop5=bool(inc[o[:5]].any())))
                    for name in save:
                        if name == m:
                            out[name][q] = [dict(tile=tid[cand[j]], score=float(x[j])) for j in o[:20]]
            for name, p in save.items():
                nio.save_json(out[name], p.format(set=s, mode=mode))
    df = pd.DataFrame(rows)
    pd.options.display.width = 250
    pd.options.display.float_format = "{:.1f}".format
    cols = ["R@1", "R@5", "R@10", "crop5"]
    df[cols] = df[cols] * 100
    print("== % per run")
    t = df.groupby(["set", "mode", "method"], sort=False)[cols].mean().reset_index()
    print(t.pivot_table(index="method", columns=["set", "mode"], values=cols, sort=False).reorder_levels([1, 2, 0], axis=1).sort_index(axis=1, level=[0, 1], sort_remaining=False).reindex(METHODS).to_string())
    print("\n== mean of the 4 runs")
    print(df.groupby("method", sort=False)[cols].mean().reindex(METHODS).to_string())
    print("\n== mean of the 4 runs, day / night, city1 / village1 (R@1, R@5, crop5)")
    for key in ("tod", "region"):
        print(df.groupby([key, "method"], sort=False)[["R@1", "R@5", "crop5"]].mean().unstack(0).reindex(METHODS).to_string())


if __name__ == "__main__":
    main()
