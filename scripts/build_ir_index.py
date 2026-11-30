"""Offline map index for the IR engine (nadir/ir_engine.py): everything the online pipeline needs from the reference map, built once.

  <out>/reference_map/<name>/ref.tif  symlink to the reference map (the dataset layout, nadir.thermal.ThermalMap reads it)
  <out>/index/tiles.json              the 256 m tiles (50 % overlap): id, bounds, image stem; one entry per geometry (both regions of the dev set share the map)
  <out>/index/descriptors.npz         tile descriptors, fp32: megaloc (N, 8448), vlad11 (N, 1024), vlad8 (N, 1024), in tiles.json order
  <out>/index/vlad_state.npz          the VLAD state FITTED ON THE MAP TILES ONLY (codebooks of 64 centres per block, whitened PCA parameters): a query is encoded blind with it
  <out>/index/meta.json               versions, sizes, check results
Checks: the refitted tile descriptors against the fp32 cache of retrieve_shared_vlad.py (the batch pipeline's), and the saved state against the cache's query descriptors
(encoding queries with the LOADED state must reproduce them: cosine >= 0.999 and the same top-20 order on a sample).

  python scripts/build_ir_index.py --out data/ir_reference [--tiles data/tiles_ir_256/tiles.json] [--cache-name megaloc_sharedvlad_fp32]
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
import torch

from nadir import io as nio
from nadir import retrieval as rt
from nadir import retrieval_best
from nadir.determinism import set_deterministic
from retrieve_shared_vlad import shared_vlad

BLOCKS = (11, 8)


def load_state(path, device="cuda"):
    """state dict of shared_vlad (centres / pca) from vlad_state.npz."""
    z = np.load(path)
    return dict(centres={b: torch.from_numpy(z[f"centres_{b}"]).to(device) for b in BLOCKS},
                pca={b: rt.pca_from_params(z[f"pca_{b}_mu"], z[f"pca_{b}_comp"], z[f"pca_{b}_scale"]) for b in BLOCKS})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiles", default="data/tiles_ir_256/tiles.json")
    ap.add_argument("--region", default="thermal_city1")
    ap.add_argument("--root", default="data/raw/thermal_uav")
    ap.add_argument("--map-name", default="changsha")
    ap.add_argument("--cache-name", default="megaloc_sharedvlad_fp32")
    ap.add_argument("--check-queries", default="benchmark_data/queries_ir_small.json")
    ap.add_argument("--n-check", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--checks-only", action="store_true", help="skip the fit: only the checks on an existing index")
    a = ap.parse_args()
    set_deterministic()
    out = Path(a.out)
    tiles = {k: v for k, v in nio.load_tiles(a.tiles).items() if v["region"] == a.region}
    tid = list(tiles)
    paths = [tiles[t]["image"] for t in tid]
    if not a.checks_only:
        build(a, out, tiles, tid, paths)
    checks(a, out, paths)


def build(a, out, tiles, tid, paths):
    (out / "index").mkdir(parents=True, exist_ok=True)
    (out / "reference_map" / a.map_name).mkdir(parents=True, exist_ok=True)
    link = out / "reference_map" / a.map_name / "ref.tif"
    if not link.exists():
        link.symlink_to((Path(a.root) / "reference_map" / a.map_name / "ref.tif").resolve())
    uniq = sorted(set(paths))  # sorted like nadir.retrieval_best.cached, whose order seeds the codebook / PCA sampling
    state = {}
    embed = shared_vlad(BLOCKS, state=state)
    t0 = time.perf_counter()
    D = embed(uniq, batch=a.batch)  # fits the codebooks and the PCA on the map tiles
    t_fit = time.perf_counter() - t0
    pos = {p: i for i, p in enumerate(uniq)}
    idx = [pos[p] for p in paths]
    desc = [d[idx] for d in D]
    np.savez(out / "index" / "descriptors.npz", megaloc=desc[0], vlad11=desc[1], vlad8=desc[2])
    arrays = {}
    for b in BLOCKS:
        arrays[f"centres_{b}"] = state["centres"][b].cpu().numpy().astype(np.float32)
        for k, v in state["pca"][b].params.items():
            arrays[f"pca_{b}_{k}"] = np.asarray(v, np.float32)
    np.savez(out / "index" / "vlad_state.npz", **arrays)
    nio.save_json({"order": tid, "tiles": {t: dict(lat_min=tiles[t]["lat_min"], lat_max=tiles[t]["lat_max"], lon_min=tiles[t]["lon_min"], lon_max=tiles[t]["lon_max"],
                                                     size_m=tiles[t]["size_m"], stem=Path(tiles[t]["image"]).stem) for t in tid}}, out / "index" / "tiles.json")
    nio.save_json(dict(n_tiles=len(tid), fit_s=t_fit, torch=torch.__version__, numpy=np.__version__, blocks=list(BLOCKS)), out / "index" / "meta.json")


def checks(a, out, paths):
    """1. the saved tile descriptors against the batch pipeline's fp32 cache (MegaLoc is identical; the VLAD codebook / PCA are refitted, so VLAD differs slightly); 2. blind-query
    encoding with the state LOADED from disk: per-block cosine against the cache's query descriptors, and the top-20 tiles of the descriptor score of the new (tiles, queries) pair
    against the cache's own (tiles, queries) pair."""
    meta = nio.load_json(out / "index" / "meta.json")
    z = np.load(out / "index" / "descriptors.npz")
    desc = [z["megaloc"], z["vlad11"], z["vlad8"]]
    qs = nio.load_queries(a.check_queries)
    qids = list(qs)[:a.n_check]
    qpaths = [qs[q]["image"] for q in qids]
    no_cache = lambda *x, **k: sys.exit("cache miss")
    try:
        temb, qemb, _ = retrieval_best.cached(no_cache, a.cache_name, paths, qpaths)
    except SystemExit:
        meta["cache_check"] = "no cache"
        nio.save_json(meta, out / "index" / "meta.json")
        return print(json.dumps(meta, indent=1))
    meta["tile_desc_max_abs_diff_vs_cache"] = [float(np.abs(c - d).max()) for c, d in zip(temb, desc)]
    meta["tile_desc_min_cosine_vs_cache"] = [float((c * d).sum(1).min()) for c, d in zip(temb, desc)]
    loaded = shared_vlad(BLOCKS, state=load_state(out / "index" / "vlad_state.npz"))
    got = [np.concatenate([loaded([p], batch=1)[j] for p in qpaths]) for j in range(3)]
    meta["query_cosine_vs_cache_min"] = [float((g * c).sum(1).min()) for g, c in zip(got, qemb)]
    z_ = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    same = 0
    for i in range(len(qids)):
        s_c = sum(z_(temb[j] @ qemb[j][i]) for j in range(3))  # the cache's own pair (old fit) vs the new index's pair (new fit + loaded state)
        s_g = sum(z_(desc[j] @ got[j][i]) for j in range(3))
        same += set(np.argsort(-s_c)[:20]) == set(np.argsort(-s_g)[:20])
    meta["query_top20_same_set"] = f"{same}/{len(qids)}"
    nio.save_json(meta, out / "index" / "meta.json")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
