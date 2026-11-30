"""Global descriptors for coarse retrieval. A model maps a list of image paths to a list of descriptor arrays, each
L2-normalised float32 (N, D); with more than one array, retrieve.py z-scores each one's cosine scores over a query's
candidate tiles and sums them. The first call must be the tiles: VLAD fits its clusters and PCA on it.
MegaLoc + PCA-whitened VLAD won the benchmark (512 m tiles, 360 queries, top tile right 75% vs 65% VLAD alone, 64%
MegaLoc alone). Add new retrievers to MODELS."""
import numpy as np
from PIL import Image

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def load_batch(paths, px):
    # shortcut: squashes non-square queries to px x px (aspect not kept); try letterboxing if it hurts recall
    return np.stack([np.asarray(Image.open(p).convert("RGB").resize((px, px), Image.BILINEAR)) for p in paths])


def fit_pca(x, dim):
    """Whitened PCA of the rows of x through the (n x n) Gram matrix, cheap when n tiles << descriptor length.
    Returns proj(y): centre, project on the top `dim` directions, give each unit spread, L2-normalise."""
    mu = x.mean(0)
    xc = (x - mu).astype(np.float64)
    val, vec = np.linalg.eigh(xc @ xc.T)
    order = np.argsort(-val)[:dim]
    val, vec = np.clip(val[order], 1e-12, None), vec[:, order]
    comp = (xc.T @ vec) / np.sqrt(val)  # unit-length principal directions, (D, dim)
    scale = 1 / np.sqrt(val / len(x))

    def proj(y):
        z = ((y - mu) @ comp) * scale
        return (z / np.linalg.norm(z, axis=1, keepdims=True)).astype(np.float32)
    proj.params = dict(mu=mu.astype(np.float32), comp=comp.astype(np.float32), scale=np.float32(scale) if np.ndim(scale) == 0 else scale.astype(np.float32))  # to save the fitted PCA
    return proj


def pca_from_params(mu, comp, scale):
    """The projection of fit_pca from its saved parameters (a deployment loads the fitted state instead of refitting on the map)."""
    mu, comp, scale = (np.asarray(x, np.float32) for x in (mu, comp, scale))

    def proj(y):
        z = ((y - mu) @ comp) * scale
        return (z / np.linalg.norm(z, axis=1, keepdims=True)).astype(np.float32)
    return proj


def anyloc_vlad(name, layer, k, pca_dim):
    """AnyLoc VLAD: value features of DINOv2 block `layer` (patch tokens), hard-assigned to k cluster centres, residuals
    summed per centre, intra- and L2-normalised (k x 768 numbers), then whitened PCA to pca_dim numbers. The first call
    (the tiles, in retrieve.py) fits the centres with cosine k-means on 64 random patches per tile and the PCA on the
    tile descriptors: gallery only, no labels. Later calls (queries) reuse both."""
    state = {}

    def embed(paths, px=518, batch=16):
        import faiss
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = torch.hub.load("facebookresearch/dinov2", name).eval().to(dev)
        mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in IMAGENET)
        rng = np.random.default_rng(0)

        def values(x):
            out = {}
            h = m.blocks[layer].attn.qkv.register_forward_hook(lambda mod, i, o: out.__setitem__("qkv", o))
            m.forward_features(x)
            h.remove()
            v = out["qkv"].float()[:, 1:, 2 * m.embed_dim:]  # value third of qkv, patch tokens (drop CLS)
            return torch.nn.functional.normalize(v, dim=2).cpu().numpy()

        def run(fn):
            out = []
            with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
                for i in range(0, len(paths), batch):
                    x = torch.from_numpy(load_batch(paths[i:i + batch], px)).to(dev).permute(0, 3, 1, 2).float() / 255
                    out.append(fn(values((x - mean) / std)))
            return np.concatenate(out)

        if "centres" not in state:
            pts = run(lambda f: f[:, rng.choice(f.shape[1], 64, replace=False)].reshape(-1, f.shape[2]))
            km = faiss.Kmeans(pts.shape[1], k, niter=50, spherical=True, seed=0)
            km.train(pts.astype(np.float32))
            state["centres"] = km.centroids
        c = torch.from_numpy(state["centres"])

        def vlad(f):
            f = torch.from_numpy(f)                                           # (B, N, D)
            a = torch.nn.functional.one_hot((f @ c.T).argmax(2), k).float()   # (B, N, k)
            r = torch.einsum("bnk,bnd->bkd", a, f) - a.sum(1)[..., None] * c  # residual sums
            r = torch.nn.functional.normalize(r, dim=2).flatten(1)
            return torch.nn.functional.normalize(r, dim=1).numpy()
        d = run(vlad).astype(np.float32)
        if "pca" not in state:
            state["pca"] = fit_pca(d, pca_dim)
        return state["pca"](d)
    return embed


def megaloc(paths, px=322, batch=16):
    """MegaLoc (torch.hub gmberton/MegaLoc): DINOv2-B + SALAD-style head trained for place recognition, 8448 numbers.
    px must be a multiple of 14; 322 is its training size. fp16 autocast on GPU."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True).eval().to(dev)
    mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in IMAGENET)
    out = []
    with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
        for i in range(0, len(paths), batch):
            x = torch.from_numpy(load_batch(paths[i:i + batch], px)).to(dev).permute(0, 3, 1, 2).float() / 255
            out.append(torch.nn.functional.normalize(m((x - mean) / std).float(), dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def megaloc_vlad():
    """MegaLoc at 322 px + VLAD (DINOv2-B block 11, 64 clusters, 518 px, whitened PCA to 1024): two descriptors whose
    scores retrieve.py fuses. Each model uses its own input size."""
    vlad = anyloc_vlad("dinov2_vitb14", 11, 64, 1024)
    return lambda paths, batch=16: [megaloc(paths, batch=batch), vlad(paths, batch=batch)]


MODELS = {"megaloc_vlad": megaloc_vlad()}
