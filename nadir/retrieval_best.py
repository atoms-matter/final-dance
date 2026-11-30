"""The best EO retriever of main (MegaLoc + 3-seed DINOv2-B VLAD + DINOv3-L VLAD, fused with the CFOG scores of scripts/cfog_rank.py), ported to
ir-bench as separate files; nadir/retrieval.py (MegaLoc + one-seed VLAD, the default here) is untouched.

anyloc_vlad_multi / megaloc_vlad_v3 are main's nadir/retrieval.py anyloc_vlad(seeds=, timm:) and megaloc_vlad(), reusing megaloc / fit_pca from
nadir.retrieval. cached() adds an embedding cache keyed by image path.
DINOv3-L (timm/vit_large_patch16_dinov3.lvd1689m) is under the DINOv3 License (Meta): NOT Apache/MIT; clause 1.b.v bars ITAR and military/warfare end uses."""
import hashlib
import os

import numpy as np

from nadir.retrieval import IMAGENET, fit_pca, load_batch, megaloc


def anyloc_vlad_multi(name, layer, k, pca_dim, seeds=(0,), px_default=518):
    """AnyLoc VLAD (see nadir.retrieval.anyloc_vlad): value features of ViT block `layer`, hard-assigned to k centres, residuals intra- and
    L2-normalised, whitened PCA to pca_dim. One codebook + PCA per k-means seed, concatenated / sqrt(n_seeds) so the cosine is the mean over seeds.
    name: a torch.hub DINOv2 name or "timm:<model>". The first call (the tiles) fits centres and PCA; later calls (queries) reuse them."""
    state = {}

    def embed(paths, px=px_default, batch=16):
        import faiss
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if name.startswith("timm:"):
            import timm
            m = timm.create_model(name[5:], pretrained=True, dynamic_img_size=True).eval().to(dev)
            cfg = timm.models.get_pretrained_cfg(name[5:])
            norm, prefix = (cfg.mean, cfg.std), m.num_prefix_tokens  # CLS + registers
        else:
            m = torch.hub.load("facebookresearch/dinov2", name).eval().to(dev)
            norm, prefix = IMAGENET, 1
        mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in norm)

        def values(x):
            out = {}
            h = m.blocks[layer].attn.qkv.register_forward_hook(lambda mod, i, o: out.__setitem__("qkv", o))
            m.forward_features(x)
            h.remove()
            v = out["qkv"].float()[:, prefix:, 2 * m.embed_dim:]  # value third of qkv, patch tokens
            return torch.nn.functional.normalize(v, dim=2).cpu().numpy()

        def run(fn):
            out = []
            with torch.no_grad():
                for i in range(0, len(paths), batch):
                    x = torch.from_numpy(load_batch(paths[i:i + batch], px)).to(dev).permute(0, 3, 1, 2).float() / 255
                    out.append(fn(values((x - mean) / std)))
            return np.concatenate(out)

        if "centres" not in state:
            rngs = [np.random.default_rng(s) for s in seeds]
            pts = run(lambda f: np.stack([f[:, r.choice(f.shape[1], 64, replace=False)].reshape(-1, f.shape[2]) for r in rngs], 1))  # (B * 64, seeds, D)
            state["centres"] = []
            for n, s in enumerate(seeds):
                km = faiss.Kmeans(pts.shape[2], k, niter=50, spherical=True, seed=s)
                km.train(np.ascontiguousarray(pts[:, n], dtype=np.float32))
                state["centres"].append(torch.from_numpy(km.centroids))

        def vlad(f):
            f = torch.from_numpy(f)  # (B, N, D)
            out = []
            for c in state["centres"]:
                a = torch.nn.functional.one_hot((f @ c.T).argmax(2), k).float()
                r = torch.einsum("bnk,bnd->bkd", a, f) - a.sum(1)[..., None] * c
                r = torch.nn.functional.normalize(r, dim=2).flatten(1)
                out.append(torch.nn.functional.normalize(r, dim=1).numpy())
            return np.stack(out, 1)  # (B, seeds, k * D)
        d = run(vlad).astype(np.float32)
        if "pca" not in state:
            state["pca"] = [fit_pca(d[:, n], pca_dim) for n in range(len(seeds))]
        return np.concatenate([p(d[:, n]) for n, p in enumerate(state["pca"])], 1) / np.sqrt(len(seeds))
    return embed


def megaloc_vlad_v3(seeds=(0, 1, 2), v3l=True):
    """MegaLoc (322 px) + DINOv2-B VLAD (block 11, 64 clusters, 518 px, PCA 1024, 3 seeds) + DINOv3-L VLAD (block 23, 64 clusters, 512 px, PCA 1024):
    three descriptors whose scores retrieve_ir.py z-scores and sums (plus the CFOG scores)."""
    parts = [lambda paths, batch: megaloc(paths, batch=batch), anyloc_vlad_multi("dinov2_vitb14", 11, 64, 1024, seeds)]
    if v3l:
        parts.append(anyloc_vlad_multi("timm:vit_large_patch16_dinov3.lvd1689m", 23, 64, 1024, px_default=512))
    return lambda paths, batch=16: [f(paths, batch=batch) for f in parts]


def cached(model, name, tiles, queries, cache_dir="runs/emb_cache", batch=16):
    """(tile descriptors, query descriptors) of model(paths) -> list of (N, D) arrays, cached by image path.
    VLAD fits its codebook and PCA on the tiles, so a cache file is valid for one tile-path set only: the file name holds the model name and a hash of
    the sorted unique tile paths. If any tile or query path is missing from it, the model is rerun on the tiles (refit, deterministic: seeded k-means)
    and then on the missing queries, and the file is updated. Returns (t, q, info) with info = {hit, tile_s, query_s} (seconds, 0 on a hit)."""
    import time
    tp = sorted(set(tiles))
    f = os.path.join(cache_dir, f"{name}_{hashlib.sha1(chr(10).join(tp).encode()).hexdigest()[:12]}.npz")
    store = {}
    if os.path.exists(f):
        z = np.load(f, allow_pickle=False)
        paths, n = list(z["paths"]), int(z["n"])
        arrs = [z[f"d{j}"] for j in range(n)]  # read each array once: z[...] inside the comprehension re-reads it per row and every row view keeps its copy alive
        store = {p: [a[i] for a in arrs] for i, p in enumerate(paths)}
    qp = sorted(set(queries))
    info = dict(hit=all(p in store for p in tp + qp), tile_s=0.0, query_s=0.0)
    if not info["hit"]:
        import torch
        t0 = time.perf_counter()
        te = model(tp, batch=batch)  # first call = the tiles
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        info["tile_s"] = time.perf_counter() - t0
        store.update({p: [d[i] for d in te] for i, p in enumerate(tp)})
        miss = [p for p in qp if p not in store]
        t0 = time.perf_counter()
        qe = model(miss, batch=batch) if miss else None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        info["query_s"] = time.perf_counter() - t0
        store.update({p: [d[i] for d in qe] for i, p in enumerate(miss)} if miss else {})
        os.makedirs(cache_dir, exist_ok=True)
        allp = sorted(store)
        n = len(next(iter(store.values())))
        np.savez(f, paths=np.array(allp), n=n, **{f"d{j}": np.stack([store[p][j] for p in allp]) for j in range(n)})
    n = len(next(iter(store.values())))
    get = lambda ps: [np.stack([store[p][j] for p in ps]) for j in range(n)]
    return get(list(tiles)), get(list(queries)), info
