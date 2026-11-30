"""Shared-backbone VLAD (retrieval only): MegaLoc's DINOv2-B runs ONCE per image (322 px, as MegaLoc itself); besides MegaLoc's descriptor, VLAD is
computed from the SAME forward pass out of the value features (qkv, last third) of two blocks: the last (--final-block 11, the layer the current
nadir/retrieval.py VLAD uses at 518 px with its own second DINOv2 pass) and an intermediate one (--mid-block 8). Cluster centres (64, spherical k-means on 64
random patches per tile) and the whitened PCA (1024, fit on --pca-tiles tiles) come from the MAP TILES only; queries reuse them.
Descriptors are cached like retrieve_ir.py (runs/emb_cache, name megaloc_sharedvlad_fp32; fp32 and deterministic, nadir/determinism.py). Reports R@5/R@10 (hit = tile centre within 300 m) and the share of
queries with the ground truth inside a top-5 800 m crop for RRF(CFOG, MegaLoc + VLAD...) with each VLAD variant, next to the current retriever
(separate 518 px DINOv2 pass), overall / day / night, and end-to-end tiles/s of the shared pass vs the two-pass one.

  python scripts/retrieve_shared_vlad.py --queries benchmark_data/queries_ir_small.json benchmark_data/queries_ir_heldout.json
"""
import argparse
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
from nadir.determinism import set_deterministic
from nadir import retrieval as rt
from nadir import retrieval_best
from nadir.geo import dist_to_bounds_m, meters_per_deg

K = 60


def shared_vlad(blocks=(11, 8), k=64, pca_dim=1024, px=322, pca_tiles=3000, seed=0, fp32=True, state=None):
    """embed(paths, batch) -> [MegaLoc (N, 8448), VLAD of blocks[0] (N, pca_dim), VLAD of blocks[1], ...]; the first call (the map tiles) fits centres and PCA."""
    state = {} if state is None else state  # a state dict with centres / pca (and model) given: no refit, the first call is already a query batch

    def embed(paths, batch=32):
        import faiss
        import torch
        dev = "cuda"
        if "model" not in state:  # loaded once per embed() closure, so per-query calls do not pay the model load
            m, grab = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True).eval().to(dev), {}
            for b in blocks:
                m.backbone.blocks[b].attn.qkv.register_forward_hook(lambda mod, i, o, b=b: grab.__setitem__(b, o))
            state["model"] = (m, grab)
        m, grab = state["model"]
        mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in rt.IMAGENET)
        rng = np.random.default_rng(seed)

        def batches():
            for i in range(0, len(paths), batch):
                x = torch.from_numpy(rt.load_batch(paths[i:i + batch], px)).to(dev).permute(0, 3, 1, 2).float() / 255
                yield (x - mean) / std

        def values(b):  # (B, N, 768) L2-normalised value features of block b's patch tokens (CLS dropped)
            v = grab[b].float()[:, 1:, 2 * 768:]
            return torch.nn.functional.normalize(v, dim=2)

        glob, feats = [], {b: [] for b in blocks}
        fit = "centres" not in state
        with torch.no_grad(), torch.autocast(dev, enabled=not fp32):
            for x in batches():
                glob.append(torch.nn.functional.normalize(m(x).float(), dim=1).cpu().numpy())
                for b in blocks:
                    f = values(b)
                    if fit:  # 64 random patches per tile for the codebook (kept), full VLAD afterwards needs the centres: store the patches' VLAD later
                        feats[b].append(f[:, torch.from_numpy(rng.choice(f.shape[1], 64, replace=False)).to(dev)].half().cpu().numpy())
                    else:
                        feats[b].append(vlad(f, state["centres"][b]).half().cpu().numpy())
        out = [np.concatenate(glob).astype(np.float32)]
        if fit:
            # pass 1 gave the sampled patches: fit the centres, then a second pass computes the VLADs of the tiles
            state["centres"], state["pca"] = {}, {}
            for b in blocks:
                pts = np.concatenate(feats[b]).reshape(-1, 768).astype(np.float32)
                km = faiss.Kmeans(768, k, niter=50, spherical=True, seed=seed)
                km.train(np.ascontiguousarray(pts))
                state["centres"][b] = torch.from_numpy(km.centroids).to(dev)
                del pts, km
                feats[b] = None  # the patches are not needed again; the 9 GB cap holds only one block's fp32 copy at a time
            # filled in place (no list + concatenate copy) in disk-backed maps: the page cache is reclaimable, so the host RAM peak stays small for any number of tiles
            feats = {b: np.lib.format.open_memmap(f"runs/emb_cache/_vlad_tmp_{os.getpid()}_{b}.npy", "w+", np.float16, (len(paths), k * 768)) for b in blocks}
            with torch.no_grad(), torch.autocast(dev, enabled=not fp32):
                i = 0
                for x in batches():
                    m(x)
                    for b in blocks:
                        feats[b][i:i + len(x)] = vlad(values(b), state["centres"][b]).half().cpu().numpy()
                    i += len(x)
        for b in blocks:
            d = feats[b] if fit else np.concatenate(feats[b])  # float16 (N, k*768): fp32 copies of every tile at once would not fit the 9 GB cap
            feats[b] = None
            if b not in state["pca"]:
                sub = np.random.default_rng(seed).choice(len(d), min(len(d), pca_tiles), replace=False)
                state["pca"][b] = rt.fit_pca(d[sub].astype(np.float32), pca_dim)
            out.append(np.concatenate([state["pca"][b](d[i:i + 500].astype(np.float32)) for i in range(0, len(d), 500)]))
            if fit:
                del d
                os.remove(f"runs/emb_cache/_vlad_tmp_{os.getpid()}_{b}.npy")
        return out

    def vlad(f, c):  # (B, N, D) -> (B, k*D) intra- and L2-normalised residuals
        import torch
        a = torch.nn.functional.one_hot((f @ c.T).argmax(2), c.shape[0]).float()
        r = torch.einsum("bnk,bnd->bkd", a, f) - a.sum(1)[..., None] * c
        return torch.nn.functional.normalize(torch.nn.functional.normalize(r, dim=2).flatten(1), dim=1)
    return embed


def rank_of(s):
    o = np.argsort(-s)
    r = np.empty(len(s), int)
    r[o] = np.arange(len(s))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", nargs="+", default=["benchmark_data/queries_ir_small.json", "benchmark_data/queries_ir_heldout.json"])
    ap.add_argument("--cfog", nargs="+", default=["runs/scores_cfog_4m_ir_small_t256.npz", "runs/scores_cfog_4m_ir_heldout_t256.npz"])
    ap.add_argument("--tiles", default="data/tiles_ir_256/tiles.json")
    ap.add_argument("--meta", default="data/raw/thermal_uav/metadata/test_Thermal.json")
    ap.add_argument("--final-block", type=int, default=11)
    ap.add_argument("--mid-block", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--radius-m", type=float, default=5000)
    ap.add_argument("--seed", type=int, default=0, help="seed of the VLAD codebook (faiss k-means), the codebook patch sampling and the PCA tile subset")
    ap.add_argument("--time-tiles", type=int, default=768)
    args = ap.parse_args()
    set_deterministic()
    tiles = nio.load_tiles(args.tiles)
    allq = {}
    for f in args.queries:
        allq.update(nio.load_queries(f))
    tid = [t for t in tiles if tiles[t]["region"] in {v["region"] for v in allq.values()}]
    T = pd.DataFrame([tiles[t] for t in tid])
    qpaths = [v["image"] for v in allq.values()]
    embed = shared_vlad((args.final_block, args.mid_block), seed=args.seed)
    temb, qemb, info = retrieval_best.cached(embed, "megaloc_sharedvlad_fp32", list(T.image), qpaths, batch=args.batch)
    print(f"shared pass: cache hit {info['hit']}, tiles {info['tile_s']:.0f} s (incl. codebook + PCA fit), queries {info['query_s']:.1f} s")
    # the current retriever's descriptors, from the cache retrieve_ir.py wrote (MegaLoc, separate 518 px VLAD)
    ctemb, cqemb, _ = retrieval_best.cached(lambda *a, **k: sys.exit("current descriptors not cached: run scripts/retrieve_ir.py"), "megaloc_vlad", list(T.image), qpaths)
    # timing: the shared pass vs the current two passes on the same tiles
    import random
    test = random.Random(0).sample(sorted(set(T.image)), args.time_tiles)
    if info["hit"]:  # the closure has no fitted state: fit it once on a tile subset (not timed)
        embed(sorted(set(T.image))[:1024], batch=args.batch)
    torch_sync()
    t1 = time.perf_counter()
    embed(test, batch=args.batch)
    torch_sync()
    t_shared = time.perf_counter() - t1
    print(f"shared pass: {args.time_tiles / t_shared:.1f} tiles/s end to end (decode + GPU + host copy; model load in every call); "
          "two separate passes (MegaLoc 322 px + DINOv2 518 px VLAD): about 22 tiles/s on 256 px tiles (runs/bench_preprocessing.json)")

    meta = ir_daynight(allq, args.meta)
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    names = ["CFOG", "current: MegaLoc + VLAD (518 px, 2 passes)", f"MegaLoc + shared VLAD block {args.final_block}", f"MegaLoc + shared VLAD block {args.mid_block}",
             f"MegaLoc + shared VLAD blocks {args.final_block} + {args.mid_block}"]
    res = []
    for qf, cf in zip(args.queries, args.cfog):
        queries = nio.load_queries(qf)
        e = np.load(cf)
        qi, ti = {q: k for k, q in enumerate(e["qid"])}, {t: k for k, t in enumerate(e["tid"])}
        cols = np.array([ti[t] for t in tid])
        clat, clon = (T.lat_min.values + T.lat_max.values) / 2, (T.lon_min.values + T.lon_max.values) / 2
        qidx = {q: i for i, q in enumerate(allq)}
        for q, v in queries.items():
            i = qidx[q]
            cand = np.flatnonzero((T.region.values == v["region"]) & (dist_to_bounds_m(v["prior_lat"], v["prior_lon"], T.lat_min.values, T.lat_max.values,
                                                                                         T.lon_min.values, T.lon_max.values) <= args.radius_m))
            s_c = e["scores"][qi[q]][cols[cand]]
            s_ml = z(temb[0][cand] @ qemb[0][i])
            sv = [z(temb[j][cand] @ qemb[j][i]) for j in (1, 2)]
            s_cur = z(ctemb[0][cand] @ cqemb[0][i]) + z(ctemb[1][cand] @ cqemb[1][i])
            r_c = rank_of(s_c)
            variants = [s_c, s_cur, s_ml + sv[0], s_ml + sv[1], s_ml + sv[0] + sv[1]]
            m_lat, m_lon = meters_per_deg(v["gt_lat"])
            dy, dx = (clat[cand] - v["gt_lat"]) * m_lat, (clon[cand] - v["gt_lon"]) * m_lon
            d, crop = np.hypot(dx, dy), (np.abs(dx) <= 400) & (np.abs(dy) <= 400)
            for n, s in zip(names, variants):
                o = np.argsort(-s) if n == "CFOG" else np.argsort(-(1 / (K + r_c + 1) + 1 / (K + rank_of(s) + 1)))  # RRF(CFOG, that score), CFOG alone for the first
                res.append(dict(set=Path(qf).stem.removeprefix("queries_ir_"), method=n if n == "CFOG" else "RRF(CFOG, " + n + ")", tod=meta.get(q, "?"),
                                **{f"R@{k}": bool((d[o[:k]] <= 300).any()) for k in (5, 10)}, crop5=bool(crop[o[:5]].any())))
    df = pd.DataFrame(res)
    pd.options.display.float_format = "{:.1f}".format
    pd.options.display.width = 220
    for s, g in df.groupby("set"):
        rows = []
        for m, gg in g.groupby("method", sort=False):
            for t, ggg in [("all", gg)] + list(gg.groupby("tod")):
                rows.append(dict(method=m, subset=t, **{c: 100 * ggg[c].mean() for c in ("R@5", "R@10", "crop5")}))
        print(f"\n{s} ({len(g) // len(names)} queries, % )")
        print(pd.DataFrame(rows).pivot_table(index="method", columns="subset", values=["R@5", "R@10", "crop5"], sort=False)
              .reorder_levels([1, 0], axis=1).sort_index(axis=1, level=0, sort_remaining=False).to_string())


def torch_sync():
    import torch
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
