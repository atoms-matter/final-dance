"""Coarse retrieval of the final pipeline (docs/handoff/final-pipeline-build-plan.md, M3).

Per photo: token search (stock tokens + photo adapter W in the shipped config; "reported" at the closest level, plus one finer level under
`finer_below_m`; the 18-version sweep at the closest level), trained BoQ + MegaLoc on one stock pass of blocks 1-7, CFOG fine and coarse,
structural. The four other rankers use the reported heading, or the sweep's winning heading with cfg desc_cfog_heading "sweep" (audit 5 Dec). The lists are fused into Q1: the sweep's first spot, then 4 wRRF spots with `reported` in the token seat, then ranks 6-30
from the same wRRF, every spot more than 128 m from the others. Coordinates are the map's CRS (metres); `to_ll` turns them into lat/lon.
The 86-version search for the fallback layer is `search86`, which stops on the clock and keeps its best version so far.
"""
from nadirx import mem_probe as MP      # memory readings (MEM_PROBE, default off)
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from coarse import fusion
from coarse.common import HIT_M, PRIOR_M, level_of, mpp_of, nms_cells
from coarse.map_reader import Pan
from coarse.photo import canvas_of, load_frame, reach
from coarse.rankers import cfog as CF, descriptors as DS, dino_tokens as PL
from nadirx.trained.boq_model import TrainedBoQ
from nadirx.trained.megaloc_model import TrainedMegaLoc

SWEEP = dict(hyp_yaw=[-10, 0, 10], hyp_scale=[0.93, 1.0, 1.07], ref_yaw=[0], ref_scale=[1.0], search="always")   # 3 x 3 x 2 polarities = 18
DEPTH, N_OUT = 20, 30
EDGE = ("cfog_fine", "cfog_coarse", "struct")


class MapPan(Pan):
    """Pan with its stretch read from preprocess (T1 path 1: pixel-identical to Pan's own), so start-up never reads the whole map."""

    def __init__(self, path, lo, hi, local=None):
        """local: Pan.local as stored in coarse_lohi.json (preprocess local_stretch), or None for the map-wide stretch."""
        self.path, self.view, self.rgb, self._s, self.w, self.local = str(path), "pan", (1, 2, 3), {}, None, local
        s = self.src()
        self.bands = list(range(1, s.count + 1))
        self.lo, self.hi = float(lo), float(hi)
        self.b, self.crs, self.res = s.bounds, s.crs, abs(s.res[0])

    def to_ll(self, x, y):
        return self.to_ll_many([(x, y)])[0]

    def to_ll_many(self, points):
        from rasterio.warp import transform
        if not points:
            return []
        xs, ys = zip(*points)
        lon, lat = transform(self.crs, "EPSG:4326", list(map(float, xs)), list(map(float, ys)))
        return list(zip(lat, lon))


def load_crop(d, px, py, radius, dev, threads=4):
    """PL.Store.load_crop with T8's change: int8 chunks read by `threads` threads and converted on the GPU one chunk at a time
    (float32, in-place divide by 127, then float16), so the result is bit-identical and the peak stays one chunk."""
    d = Path(d)
    m = json.load(open(d / "meta.json"))
    k, s = m["chunk"], m["s"]
    r0 = max(0, int((m["y0"] - py - radius) / s) // k)
    r1 = min((m["H"] - 1) // k, int((m["y0"] - py + radius) / s) // k)
    c0 = max(0, int((px - radius - m["x0"]) / s) // k)
    c1 = min((m["W"] - 1) // k, int((px + radius - m["x0"]) / s) // k)
    if r1 < r0 or c1 < c0:
        return None
    h, w = min((r1 + 1) * k, m["H"]) - r0 * k, min((c1 + 1) * k, m["W"]) - c0 * k
    C = min(int(m["C"]), int(PL.DEFAULTS["dims"]))     # a store with more PCA channels than the photo side uses (dims): its first C channels are
    M = torch.empty((C, h, w), dtype=torch.float16, device=dev)     # that projection (PCA directions are ordered by spread). Both are 128 today.
    V = torch.empty((h, w), dtype=torch.float32, device=dev)
    ij = [(i, j) for i in range(r0, r1 + 1) for j in range(c0, c1 + 1)]
    read = lambda t: (t, np.load(d / f"m_{t[0]}_{t[1]}.npy"), np.load(d / f"v_{t[0]}_{t[1]}.npy"))
    with ThreadPoolExecutor(threads) as ex:
        for (i, j), a, v in ex.map(read, ij):
            y, x = (i - r0) * k, (j - c0) * k
            M[:, y:y + a.shape[1], x:x + a.shape[2]] = torch.from_numpy(a[:C]).to(dev).float().div_(PL.INT8_SCALE).half()
            V[y:y + v.shape[0], x:x + v.shape[1]] = torch.from_numpy(v).to(dev)
    return PL.Store(M, V[None], m["x0"] + c0 * k * s, m["y0"] - r0 * k * s, s, torch.tensor(m["mean"][:C]), torch.tensor(m["std"][:C]))


def token_levels(store, pca):
    """Validate level metadata against the PCA used for query tokens."""
    mean, components, _ = pca
    channels = mean.numel() if components is None else components.shape[1]
    levels = []
    for meta in store.glob("L*/meta.json"):
        suffix = meta.parent.name[1:]
        if not suffix.isdigit():
            continue
        count = json.loads(meta.read_text())["C"]
        if count != channels:
            raise ValueError(f"{meta.parent} has {count} token channels, but the matcher uses {channels}. Rebuild this token store.")
        levels.append(int(suffix))
    if not levels:
        raise FileNotFoundError(f"No prepared token levels under {store}")
    return sorted(levels)


class Desc(DS.Descriptors):
    """BoQ + MegaLoc. The map side (the bank) is stock; the photo side is boq_main / megaloc_main after ONE stock pass of blocks 1-7 (T7 build note).
    The bank may be int8 with one fp32 scale per descriptor (T4 arm B: `<name>_s_<i>_<j>.npy` beside each int8 chunk)."""

    def __init__(self, ext, heads, dev, boq_ckpt, mega_ckpt, photo_only=True, half=False, merge_lora=False, read_threads=4, photo_stock=False,
                 twin_ckpt=None):
        super().__init__(ext, heads, dev)
        self.read_threads = max(1, int(read_threads))
        self.photo = False
        self.tm_twin = None
        if photo_stock:     # job A arm stock_desc: the photo side is the stock heads, exactly DS.Descriptors.embed (the bank is stock too)
            return
        cb = torch.load(boq_ckpt, map_location="cpu", weights_only=False)
        c = cb["cfg"]
        self.tb = TrainedBoQ(ext, heads, c["first"], c["lora_from"], c["r"], c["alpha"]).to(dev).eval()
        assert not self.tb.load_state_dict(cb["trained"], strict=False).unexpected_keys
        cm = torch.load(mega_ckpt, map_location="cpu", weights_only=False)
        self.tm = TrainedMegaLoc(ext, heads, cm["r"], cm["alpha"]).to(dev).eval()
        assert not self.tm.load_state_dict(cm["trained"], strict=False).unexpected_keys
        assert self.tb.first == PL.SHARED_BLOCKS, "trained BoQ must start after the shared blocks"
        if twin_ckpt:       # job B shadow arm mega_twin: a second MegaLoc photo side, swapped in by locate_twin
            ct = torch.load(twin_ckpt, map_location="cpu", weights_only=False)
            self.tm_twin = TrainedMegaLoc(ext, heads, ct["r"], ct["alpha"]).to(dev).eval()
            assert not self.tm_twin.load_state_dict(ct["trained"], strict=False).unexpected_keys
        self.photo = True
        if merge_lora:      # opt-in: each LoRA folded into its weight (W + scale * up @ down, in fp32): 40 fewer small matmuls per photo, values move in the last bits
            for mod in (self.tb, self.tm, self.tm_twin):
                if mod is not None:
                    fold_lora(mod)
        if half and str(dev).startswith("cuda"):     # fp16-stored photo-side weights: only run under autocast in embed(), so the same arithmetic (PL.half_weights)
            for mod in (self.tb, self.tm, self.tm_twin):
                if mod is not None:
                    PL.half_weights(mod)
        if photo_only:      # serving: the bank is built, so the stock heads are not needed (T7: 1.92 -> 1.15 GiB)
            del heads.boq_blocks, heads.mega_blocks, heads.boq, heads.mega, heads.norm
            if dev == "cuda":
                torch.cuda.empty_cache()

    @torch.no_grad()
    def embed(self, a):
        if not self.photo:
            return super().embed(a)
        x = F.interpolate(self.ext.prep(a.to(self.dev)), size=(DS.WIN, DS.WIN), mode="bilinear", antialias=True)
        if getattr(self, "trt", None) is not None and len(x) == 1:      # nadirx/trt.py part desc (off by default)
            qb, qm = self.trt(x)
            return F.normalize(qb.float(), dim=-1), F.normalize(qm.float(), dim=-1)
        with torch.autocast("cuda", enabled=x.device.type == "cuda"):
            t = self.ext.trunk(x)
            b = t
            for blk in self.tb.blocks:
                b = blk(b)
            B, _, C = b.shape
            h = x.shape[2] // self.ext.cell
            qb = self.tb.head(b[:, 1:].permute(0, 2, 1).reshape(B, C, h, h))
            m = t
            for blk in self.tm.blocks:
                m = blk(m)
            m = self.tm.norm(m)
            qm = self.tm.mega(m[:, 1:].reshape(B, h, h, C).permute(0, 3, 1, 2), m[:, 0])
        return F.normalize(qb.float(), dim=-1), F.normalize(qm.float(), dim=-1)

    def locate_twin(self, *a, **k):
        """locate with megaloc_twin on the photo side (BoQ unchanged). The TensorRT desc engine (if any) is the main MegaLoc's, so not used here."""
        main, self.tm = self.tm, self.tm_twin
        eng, self.trt = getattr(self, "trt", None), None
        try:
            return self.locate(*a, **k)
        finally:
            self.tm, self.trt = main, eng

    def similarity(self, d, px, py, qb, qm):
        """DS.Descriptors.similarity, reading int8 chunks (with their scale files) or fp16 chunks."""
        d, dev = Path(d), self.dev
        m = json.load(open(d / "meta.json"))
        k, step, x0, y0 = m["chunk"], m["step"], m["x0"], m["y0"]
        radius = PRIOR_M + m["side"] / math.sqrt(2)
        i0, i1 = max(0, int((y0 - py - radius) / step) // k), min((m["rows"] - 1) // k, int((y0 - py + radius) / step) // k)
        j0, j1 = max(0, int((px - radius - x0) / step) // k), min((m["cols"] - 1) // k, int((px + radius - x0) / step) // k)
        if i1 < i0 or j1 < j0:
            return None
        H, W = min((i1 + 1) * k, m["rows"]) - i0 * k, min((j1 + 1) * k, m["cols"]) - j0 * k
        Sb, Sm, ok = torch.zeros(H, W, device=dev), torch.zeros(H, W, device=dev), torch.zeros(H, W, dtype=torch.bool, device=dev)

        def near(i, j):
            """Does chunk (i, j)'s area of window centres come within `radius` of (px, py)? Cells farther than that are masked below, so a
            chunk wholly outside the circle (about 1/5 of a square crop) need not be read: the same answers, less disk."""
            cx0, cx1 = x0 + j * k * step, x0 + ((j + 1) * k - 1) * step
            cy1, cy0 = y0 - i * k * step, y0 - ((i + 1) * k - 1) * step
            return math.hypot(max(cx0 - px, 0, px - cx1), max(cy0 - py, 0, py - cy1)) <= radius

        def read(ij):
            i, j = ij
            out = [np.load(d / f"ok_{i}_{j}.npy")]
            for name in ("boq", "mega"):
                a = np.load(d / f"{name}_{i}_{j}.npy")
                out += [a, np.load(d / f"{name}_s_{i}_{j}.npy") if a.dtype == np.int8 else None]
            return ij, out
        todo = [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1) if near(i, j)]
        with ThreadPoolExecutor(self.read_threads) as ex:      # files read ahead on threads while the GPU scores the chunk before
            for (i, j), (o, ab, sb, am, sm) in ex.map(read, todo):
                o = torch.from_numpy(o).to(dev)
                y, x = (i - i0) * k, (j - j0) * k
                ok[y:y + o.shape[0], x:x + o.shape[1]] = o
                for a, sc, q, S in ((ab, sb, qb, Sb), (am, sm, qm, Sm)):
                    v = torch.from_numpy(a).to(dev).float() @ q
                    if sc is not None:
                        v = v * torch.from_numpy(sc).to(dev)
                    S[y:y + o.shape[0], x:x + o.shape[1]] = v
        xs = x0 + (j0 * k + torch.arange(W, device=dev)) * step
        ys = y0 - (i0 * k + torch.arange(H, device=dev)) * step
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return Sb, Sm, xx, yy, ok & (torch.hypot(xx - px, yy - py) <= radius)


def fold_lora(module):
    """Replace every Lora(base, r, alpha) wrapper inside `module` by its base Linear with the update folded in: W' = W + scale * up @ down (fp32)."""
    import torch.nn as nn
    for name, child in list(module.named_children()):
        if hasattr(child, "base") and hasattr(child, "down") and hasattr(child, "up") and isinstance(child.base, nn.Linear):
            base = child.base
            with torch.no_grad():
                w = base.weight.float() + child.scale * (child.up.weight.float() @ child.down.weight.float())
                base.weight.copy_(w.to(base.weight.dtype))
            setattr(module, name, base)
        else:
            fold_lora(child)
    return module


def quantize_bank(d, src=None):
    """fp16 bank chunks -> int8 + one fp32 scale per descriptor (largest value -> 127, rounded; T4 arm B). In place (src None) or from a
    finished fp16 bank `src` into `d`, chunk by chunk."""
    import shutil
    d = Path(d)
    src = Path(src) if src else d
    d.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("*.npy")):
        name = p.name.split("_")[0]
        if name not in ("boq", "mega") or p.name.startswith(f"{name}_s_"):
            if src != d and not p.name.startswith(("boq_s_", "mega_s_")):
                shutil.copy(p, d / p.name)
            continue
        a = np.load(p)
        if a.dtype == np.int8:
            if src != d:
                shutil.copy(p, d / p.name)
            continue
        a = a.astype(np.float32)
        s = np.abs(a).max(-1, keepdims=True) / 127.0
        s[s == 0] = 1.0
        q = np.clip(np.rint(a / s), -127, 127).astype(np.int8)
        np.save(d / p.name.replace(f"{name}_", f"{name}_s_", 1), s[..., 0].astype(np.float32))
        np.save(d / p.name, q)
    if src != d:
        shutil.copy(src / "meta.json", d / "meta.json")


def pick(lists, n=5):
    """T6's slot rule: take each list's share of slots, then fill from the lists in order; every spot > 128 m from those already taken."""
    out = []

    def add(spots, room):
        for s in spots:
            if room <= 0 or len(out) == n:
                return
            if all(math.hypot(s[0] - p[0], s[1] - p[1]) > HIT_M for p in out):
                out.append(tuple(s))
                room -= 1
    for spots, slots in lists:
        add(spots, slots)
    for spots, _ in lists:
        add(spots, n)
    return out


def merge_levels(lists):
    """T10 part 0: reported lists of several levels merged by RRF (K 60), a spot counting each list's best spot within 128 m."""
    if len(lists) == 1:
        return list(lists[0])
    pool = [tuple(s) for l in lists for s in l]
    if not pool:
        return []
    P = np.array(pool)
    v = np.zeros(len(P))
    for l in lists:
        if not len(l):
            continue
        q = np.array(l)
        d = np.hypot(P[:, None, 0] - q[None, :, 0], P[:, None, 1] - q[None, :, 1]) <= HIT_M
        v += np.where(d.any(1), 1 / (60 + d.argmax(1) + 1), 0)
    return [pool[i] for i in np.argsort(-v, kind="stable")]


def wrrf(answers, tokens, gsd, side):
    """audit 5 Dec: depth and length passed in (this used to overwrite fusion.DEPTH / N_OUT for the whole process)."""
    return fusion.fuse({**{m: answers[m] for m in EDGE + ("desc",)}, "tokens": tokens}, *fusion.radii(gsd, side), depth=DEPTH, n_out=N_OUT)[0]


LOOK_DIRS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))   # (east, north) unit steps: E, N, W, S (the 9 Nov looks test)


def add_looks(q, mode, d=160.0, dirs=None, z=None, top_z=None):
    """Extra looks at Q1 rank 1 (run-1 analysis: best-ship's top 5 holds 3-4 differently centred crops of the true place, ours one).
    Shifted copies of rank 1 by d metres E, N, W, S (map metres). mode "tail" (arm A): Q1 top 5, then the 4 looks (ranks 6-9, matched only
    if the top 5 give no answer, at the fallback threshold), then Q1 ranks 6+. mode "top" (arm B): rank 1, the E and N looks, Q1 ranks 2-3
    in the top 5 (top-5 threshold and gsd retry), then the W and S looks, Q1 ranks 4+. Always 30 spots. Rank 1 is unchanged, so the
    last-answer rule and the guess are unchanged.
    top_z (cfg looks_top_z, default None = off): when the sweep's z is at or above it, Q1 is rank 1 and its 4 looks only (5 spots);
    with topk >= 5 all five are matched in the main pass and the one with most inliers answers. Q1 ranks 2-30 are dropped: on exact
    metadata (d1 + dev2, 4 Dec) the truth was never off rank 1 above z 5.66."""
    if not mode or not q:
        return q
    x, y = q[0]
    dirs = LOOK_DIRS if dirs is None else dirs   # cfg looks_dirs (IDEA-523, from MVP_Orin-FoggyMIND): normalised, every look d metres from rank 1
    assert len(dirs) == 4, "looks_dirs needs 4 directions"
    lk = [(x + d * e / math.hypot(e, n), y + d * n / math.hypot(e, n)) for e, n in dirs]
    if top_z is not None and z is not None and z >= float(top_z):
        return [q[0], *lk]      # cfg looks_top_z (hybrid, IDEA-536): sure of rank 1, so rank 1 + its 4 looks only, all in the main pass
    out = q[:5] + lk + q[5:] if mode == "tail" else [q[0], lk[0], lk[1], *q[1:3], lk[2], lk[3], *q[3:]]
    return out[:30]


def q1(sweep, reported, answers, gsd, side, z=None, fuse_below=None):
    """Q1: the sweep's first spot, then 4 wRRF spots (reported in the token seat), then wRRF to 30.
    IDEA-523 (cfg rank1_fusion_below_z, default off): when the sweep's z is below it, wRRF #1 takes slot 1 and the sweep's spot slot 2."""
    W = wrrf(answers, reported, gsd, side)
    if fuse_below is not None and z is not None and z < float(fuse_below) and W:
        top = pick([(W, 1), (sweep[:1], 1), (W, 3)])     # only the sweep's first spot: a second sweep spot must not enter when it equals wRRF #1
    else:
        top = pick([(sweep, 1), (W, 4)])
    return pick([(top, 5), (W, 30)], 30)


def info_frac(canvas, mask_cells, cell, tau):
    """Flat-photo guard, share check only (best-ship nadir/coarse/dino_tokens.py:435-443): the share of valid tokens whose pixels have a
    standard deviation of at least tau. No token is masked; the caller only uses it to block coarse-only answers."""
    x = torch.from_numpy(canvas.astype(np.float32))[None, None]
    mu = F.avg_pool2d(x, cell)
    sd = (F.avg_pool2d(x * x, cell) - mu * mu).clamp(min=0).sqrt()
    info = (sd >= float(tau)).float()[0]
    mk = mask_cells.cpu()
    return float((mk * info).sum()) / float(mk.sum().clamp(min=1))


W_SHA256 = "3d2b9e4a8b5f76a21b0fd50fe5161df61c6bcbe197d6791774d5d7704933466d"   # coarse_photo_lora.pt (W: r 4, alpha 2.0, facet v9, step 240)


def photo_lora_path(cfg, log=print):
    """cfg coarse_photo_lora: "none" / unset -> None; a bare file name is looked up in cfg["models"], then in engine/weights/ (W ships
    there, 1.4 MB). The file must be W (sha256) unless
    coarse_photo_lora_any is set, so a same-named checkpoint cannot slip in."""
    name = str(cfg.get("coarse_photo_lora") or "none")
    if name.lower() == "none":
        return None
    p = Path(name) if Path(name).is_absolute() or "/" in name else Path(cfg["models"]) / name
    if not p.exists() and p.name == "coarse_photo_lora.pt":       # not copied into the models folder: use the copy shipped in the repo
        p = Path(__file__).resolve().parent.parent / "weights" / p.name
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    log(f"COARSE photo LoRA = {p} sha256 {h[:16]}")
    if not cfg.get("coarse_photo_lora_any"):
        assert h == W_SHA256, f"{p}: sha256 {h[:16]} is not coarse adapter W ({W_SHA256[:16]})"
    return str(p)


def check_candidate_dem(cfg):
    """cfg coarse_candidate_dem: "lean" = one-scale sweep plus one scale predicted from the DEM at the reported spot
    (branch dem-integration, lean_dem arm), or off. Rejects an arm this path cannot honour before any weights load:
    the predicted sweep is a single hypothesis, so it needs the one-scale sweep with no refinement and all polarities."""
    mode = cfg.get("coarse_candidate_dem")
    if mode in (None, False, "off", "none"):
        return None
    if mode != "lean":
        raise ValueError(f"coarse_candidate_dem: 'lean' or off, not {mode!r}")
    if cfg.get("sweep_polarity", "all") != "all":
        raise ValueError(f"coarse_candidate_dem 'lean' needs sweep_polarity 'all', not {cfg.get('sweep_polarity')!r}")
    return mode


class Coarse:
    def __init__(self, cfg, dev="cuda", log=print):
        self.cfg, self.dev, self.log = cfg, dev, log
        torch.manual_seed(cfg.get("seed", 42))
        lora = None if str(cfg.get("maplora")).lower() == "none" else cfg["maplora"]       # job A arm stock_tokens: stock DINOv2 tokens
        pre = Path(cfg["preprocess"])
        self.store = Path(cfg.get("tokens_dir") or pre / ("tokens" if lora else "tokens_stock"))
        stamp = self.store.parent / "token_checkpoint.sha256"
        if lora and self.store.name == "tokens" and stamp.is_file():
            current = hashlib.sha256(Path(lora).read_bytes()).hexdigest()
            if current != stamp.read_text().strip():
                raise ValueError(f"MapLoRA checkpoint does not match the prepared tokens in {self.store}")
        photo = None if lora else photo_lora_path(cfg, log)       # coarse adapter W (photo-side LoRA on the stock tokens); off unless set
        self.ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], dev, lora=lora, half=cfg.get("half_weights", True),
                           photo_lora=photo, photo_lora_scale=float(cfg.get("coarse_photo_lora_scale", 1.0)))
        self.shadow = list(cfg.get("shadow_arms") or [])
        self.desc = None
        if not cfg.get("no_desc") or "mega_twin" in self.shadow:
            heads = DS.Heads(self.ext, cfg["heads_dir"], dev)
            stock_desc = bool(cfg.get("photo_stock"))
            self.desc = Desc(self.ext, heads, dev, cfg["boq_ckpt"], cfg["mega_ckpt"], photo_only=cfg.get("photo_only", True) and not stock_desc,
                             half=cfg.get("half_weights", True), merge_lora=cfg.get("merge_head_lora", False),
                             photo_stock=stock_desc, twin_ckpt=cfg.get("mega_twin_ckpt") if "mega_twin" in self.shadow else None)
        self.cf = CF.Cfog(dev, fused=cfg.get("fused_kernels", False), antialias=cfg.get("cfog_antialias", False))     # 30 Nov council: off until scored
        lohi = json.load(open(Path(cfg["preprocess"]) / "coarse_lohi.json"))
        self.scene = MapPan(cfg["map"], lohi["lo"], lohi["hi"], lohi.get("local"))
        self.facet = PL.DEFAULTS["facet"]
        pcas = {}
        if lora is None:    # stock tokens: the store's own fitted PCA (preprocess tokens_variant "stock"), shared by its levels
            pp = sorted(self.store.glob("L*/pca.pt"))
            assert pp, f"no stock token store (pca.pt) under {self.store}"
            pcas[self.facet] = PL.Store.load_pca(pp[0].parent, dev)
            mu_, V_ = pcas[self.facet][0], pcas[self.facet][1]
            if V_ is not None and V_.shape[1] > PL.DEFAULTS["dims"]:     # a store PCA wider than dims (both 128 today): keep its first dims (as load_crop)
                pcas[self.facet] = (mu_, V_[:, :PL.DEFAULTS["dims"]].contiguous()) + tuple(pcas[self.facet][2:])
        self._built = token_levels(self.store, pcas.get(self.facet, self.ext.fixed_pca))
        speed = dict(corr_batch=int(cfg.get("corr_batch", PL.DEFAULTS["corr_batch"])), drop_blank=cfg.get("drop_blank"),
                     fft_cache=bool(cfg.get("fft_cache", PL.DEFAULTS["fft_cache"])),
                     invert_photo_only=bool(cfg.get("invert_photo_only", False)), nms_round=cfg.get("nms_round", "floor"))     # audit 5 Dec flags     # audit 19 Nov (as FoggyMIND fb1b50a): memory only (8 GB laptop GPU); default unchanged
        self.loc_sweep = PL.Locator(self.ext, pcas, self.facet, dev, {**SWEEP, **speed, "polarity_from": cfg.get("sweep_polarity", "all")})
        if check_candidate_dem(cfg) and cfg.get("v2_search", "orig") != "orig":     # raises here, not mid-frame, if the arm cannot run with this sweep
            log("COARSE_CANDIDATE_DEM IGNORED: v2_search runs search_v2, which never calls Locator._scale_sweep, so the DEM-predicted scale is not "
                "searched (audit 5 Dec); set v2_search orig to use it")
        self.loc_rep = PL.Locator(self.ext, pcas, self.facet, dev, dict(search="off", **speed))
        self.loc86 = PL.Locator(self.ext, pcas, self.facet, dev, dict(search="always", **speed))
        self.bank = Path(cfg.get("bank_dir") or pre / "bank")
        self.cfog_dir = Path(cfg.get("cfog_dir") or pre / "cfog")
        if not (cfg.get("no_desc") or cfg.get("desc_off")):
            self.check_bank()

    def check_bank(self):
        """audit 5 Dec: say at start-up, loudly, if a bank side the altitude range needs is missing or was marked skipped (a frame that needs it
        then gets empty BoQ / MegaLoc lists instead of an engine error, see locate)."""
        from nadirx.preprocess import needed
        sides = needed(dict(self.cfg.get("preprocess_cfg") or {}))[1]
        bad = [s for s in sides if not (self.bank / str(s) / "meta.json").exists()]
        self.bank_missing = bad
        if bad:
            self.log(f"BANK MISSING: sides {bad} m have no meta.json under {self.bank}; frames that need them run without BoQ / MegaLoc")
        return bad

    def _crop(self, f, level, px, py, err_cfg, loc=None):
        """loc: the Locator this crop is for. cfg crop_scale "locator" (audit 5 Dec) sizes the crop for that locator's largest photo scale (1.07
        for the sweep, 1.0 for reported-only); "defaults" (old) sizes every crop for the 86-version grid's 1.15 x 1.05 = 1.2075."""
        if self.cfg.get("crop_scale", "defaults") == "locator" and loc is not None:
            c = loc.cfg
            top = 1.0 if c.get("search") == "off" else max(c["hyp_scale"]) * max(c["ref_scale"])
        else:
            top = max(PL.DEFAULTS["hyp_scale"]) * max(PL.DEFAULTS["ref_scale"])
        top *= 1 + float((err_cfg or {}).get("scale_err", 0))
        far = reach(f, mpp_of(level), self.ext.cell, top)
        st = load_crop(self.store / f"L{level}", px, py, PRIOR_M + min(2000.0, far), self.dev)
        mk = getattr(self, "mask_xy", None)
        if st is not None and mk:      # impostor test: the map's tokens within mk[2] m of the truth are removed, so the sweep's z is honest
            h, w = st.M.shape[1:]
            xs = st.x0 + (torch.arange(w, device=st.M.device) + 0.5) * st.s
            ys = st.y0 - (torch.arange(h, device=st.M.device) + 0.5) * st.s
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            gone = torch.hypot(xx - mk[0], yy - mk[1]) <= mk[2]
            st.M[:, gone] = 0
            st.V[:, gone.to(st.V.device)] = 0
        return st

    def levels(self, f):
        L = level_of(f["gsd"])
        if L not in self._built:
            L2 = min(self._built, key=lambda b: abs(b - L))
            self.log(f"token level L{L} not built: using L{L2}")
            L = L2
        use_finer = (L - 1 in self._built and f["h"] < float(self.cfg.get("finer_below_m", 1000.0))
                     and self.cfg.get("finer_level", True))
        rep = [L, L - 1] if use_finer else [L]
        return L, rep

    @torch.no_grad()
    def locate(self, f, px, py, err_cfg=None, on_tokens=None):
        """-> dict(q1 = [(x, y)] up to 30, z_sweep, z_reported, info_frac, lists per ranker, side, seconds per stage)."""
        err_cfg = err_cfg or {}
        t0 = time.time()
        out = dict(t={})
        L, rep_levels = self.levels(f)
        reported_lists = []
        sweep, z_sweep, z_rep = [], -1e9, -1e9
        for lev in rep_levels:
            st = self._crop(f, lev, px, py, err_cfg, self.loc_sweep if lev == L else self.loc_rep)
            if st is None:
                continue
            if lev == L:
                r = _at_level(self.loc_sweep, f, self.scene, st, px, py, err_cfg, lev)
                sweep = r.get("searched") or r.get("reported") or []
                z_sweep = r.get("z_searched") if r.get("searched") else r.get("z_reported", -1e9)
                z_rep = r.get("z_reported", -1e9)
                out["hyp"] = r.get("hyp")
            else:
                r = _at_level(self.loc_rep, f, self.scene, st, px, py, err_cfg, lev)
            reported_lists.append(r.get("reported") or [])
            out["n_versions"] = out.get("n_versions", 0) + (r.get("n_versions") or 0)     # photo versions through DINO, all levels
            del st
        out["t"]["tokens"] = time.time() - t0
        MP.stage("after_tokens")
        reported = merge_levels(reported_lists) if reported_lists else []
        if self.dev == "cuda":
            torch.cuda.empty_cache()
        fuse_below = self.cfg.get("rank1_fusion_below_z")
        if (on_tokens is not None and self.cfg.get("early_fine_skip_low_z") and fuse_below is not None and z_sweep < float(fuse_below)):
            on_tokens, out["early_fine_skipped"] = None, True     # audit 5 Dec: Q1 rank 1 will be wRRF #1, not sweep[0], so no head start on it
        if on_tokens is not None:     # early fine (pipeline cfg early_fine, default off): the token search's list goes out before CFOG runs
            try:
                on_tokens(sweep)
            except Exception as exc:      # never costs the coarse answer
                out["early_fine_err"] = f"{type(exc).__name__}: {exc}"[:200]
        t1 = time.time()
        answers = {}
        hy = out.get("hyp") or {}
        dyaw = float(hy.get("dyaw") or 0.0) if self.cfg.get("desc_cfog_heading", "reported") == "sweep" else 0.0
        out["desc_cfog_dyaw"] = dyaw
        if self.cfg.get("no_desc") or self.cfg.get("desc_off"):     # desc_off (speed_v2 name) = no_desc. audit 19 Nov (default off): no BoQ / MegaLoc bank rankers (the banks are ~118 GB of ~278 GB at 100 x 100 km; alone they add the truth to the top 5 on 2 of 500 dev2 frames)
            for name in ("boq", "megaloc", "desc"):
                answers[name], out[f"z_{name}"] = [], 0.0
        else:
            try:        # audit 5 Dec: a missing or broken bank side costs this ranker, not the frame (it was an engine error -> no_match)
                for name, (spots, z) in self.desc.locate(f, self.scene, self.bank, px, py, err_cfg, dyaw=dyaw).items():
                    answers[name], out[f"z_{name}"] = spots, z
            except Exception as exc:
                for name in ("boq", "megaloc", "desc"):
                    answers[name], out[f"z_{name}"] = [], 0.0
                out["desc_error"] = f"{type(exc).__name__}: {exc}"[:200]
                self.log(f"desc ranker failed, frame goes on without it: {out['desc_error']}")
        out["t"]["desc"] = time.time() - t1
        t2 = time.time()
        zskip = self.cfg.get("cfog_skip_z")
        if zskip is not None and z_sweep >= float(zskip):      # speed_v2 (default off): token search already confident, CFOG / structural not run
            for name in EDGE:
                answers[name], out[f"z_{name}"] = [], 0.0
            out["cfog_skipped"] = True
        else:
            try:
                for name, (spots, z) in self.cf.locate(f, self.scene, self.cfog_dir, px, py, err_cfg, dyaw=dyaw).items():
                    answers[name], out[f"z_{name}"] = spots, z
            except Exception as exc:
                for name in EDGE:
                    answers[name], out[f"z_{name}"] = [], 0.0
                out["cfog_error"] = f"{type(exc).__name__}: {exc}"[:200]
                self.log(f"CFOG / structural failed, frame goes on without them: {out['cfog_error']}")
        out["t"]["cfog"] = time.time() - t2
        MP.stage("after_cfog")
        side = DS.Descriptors.side_of(f)
        shadow = {}
        if "finer_off" in self.shadow and reported_lists:     # Q1 from the closest level's reported list only (rep_levels[0] is the closest)
            shadow["finer_off"] = q1(sweep, reported_lists[0], answers, f["gsd"], side)
        if "mega_twin" in self.shadow and self.desc.tm_twin is not None:
            tw = dict(answers)
            for name, (spots, z) in self.desc.locate_twin(f, self.scene, self.bank, px, py, err_cfg, dyaw=dyaw).items():
                tw[name] = spots
            shadow["mega_twin"] = q1(sweep, reported, tw, f["gsd"], side)
        out["shadow"] = shadow
        out.update(q1=add_looks(q1(sweep, reported, answers, f["gsd"], side, z_sweep, fuse_below), self.cfg.get("looks"),
                                float(self.cfg.get("looks_m", 160.0)), self.cfg.get("looks_dirs"), z_sweep, self.cfg.get("looks_top_z")), sweep=sweep, reported=reported, z_sweep=z_sweep, z_reported=z_rep,
                   lists=answers, side=side, level=L, rep_levels=rep_levels)
        tau = self.cfg.get("flat_tau")
        if tau is not None:
            img = load_frame(f["path"], f["cam"])
            cv, mk = canvas_of(f, img, self.scene.north_az(float(f["lat"]), float(f["lon"])), mpp_of(L), self.ext.cell, err_cfg)
            cells = (F.avg_pool2d(torch.from_numpy(mk.astype(np.float32))[None, None], self.ext.cell) >= PL.CELL_VALID).float()[0]
            out["info_frac"] = info_frac(cv, cells, self.ext.cell, tau)
        out["t"]["total"] = time.time() - t0
        return out

    @torch.no_grad()
    def warm(self):
        """Pipeline.warm: DINO on a batch of canvases (dense and, if on, sparse), the token correlation and peaks, BoQ / MegaLoc's photo side,
        and CFOG / structural features with a small masked NCC, all on stand-in inputs."""
        dev, n = self.dev, 33 * self.ext.cell
        x = torch.full((self.loc_sweep.cfg["batch"], 1, n, n), 128, dtype=torch.uint8, device=dev)
        v = torch.ones((len(x), 1, n, n), device=dev)
        self.ext(x)
        if self.loc_sweep.cfg.get("drop_blank") is not None:
            self.ext(x, valid=v, ring=int(self.loc_sweep.cfg["drop_blank"]))
        M = F.normalize(torch.randn(16, 300, 300, device=dev), dim=0)
        fft, fv = PL.MapFFT(M, True, self.loc_sweep.cfg["corr_batch"]), PL.MapFFT(torch.ones(1, 300, 300, device=dev), True, self.loc_sweep.cfg["corr_batch"])
        K = [F.normalize(torch.randn(16, 33, 33, device=dev), dim=0)] * 2
        S = PL.correlate_many(K, [torch.ones(1, 33, 33, device=dev)] * 2, fft, fv)[0]
        PL.peaks(S, torch.ones_like(S, dtype=torch.bool), 20, 10)
        PL.peaks(S, torch.ones_like(S, dtype=torch.bool), 4, 10)
        if self.desc is not None:
            self.desc.embed(torch.full((1, 1, 256, 256), 128, dtype=torch.uint8))
        g = torch.from_numpy(np.random.default_rng(0).integers(0, 255, (400, 400), dtype=np.uint8)).to(dev)
        q, mk = g[100:220, 120:260], torch.ones(120, 140, device=dev)
        for feat in (CF.cfog, CF.structural):
            if self.cf.fused and feat in CF.FUSED:
                fm, sq = CF.FUSED[feat](g, True)
                Fm, Fsq, shape = CF.map_fft(fm, sq)
                CF.masked_ncc_fused(Fm, Fsq, shape, CF.FUSED[feat](q, False)[0], mk, 400, 400)
            else:
                Fm, Fsq, shape = CF.map_fft(feat(g))
                CF.masked_ncc(Fm, Fsq, shape, feat(q), mk, 400, 400)
        if dev == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def search86(self, f, px, py, err_cfg, remaining):
        """The fallback's 86-version search at the closest level. Checks the clock between batches and keeps its best version so far
        (abstention plan step 3b). -> dict(spot, z, hyp, seconds, first_pass=(spot, z), stopped) or None."""
        t0 = time.time()
        L = self.levels(f)[0]     # audit 19 Nov: the built-level clamp (levels()) must apply here too; level_of() alone crashed 3 km frames on a map without L15
        try:
            st = self._crop(f, L, px, py, err_cfg)
        except FileNotFoundError as exc:     # a missing token level must never take the process down (3 failures in a row end the run)
            self.log(f"search86 skipped: {exc}")
            return None
        if st is None:
            return None
        r = _search_stoppable(self.loc86, f, self.scene, st, px, py, err_cfg, L, remaining)
        r["seconds"] = time.time() - t0
        return r


def _at_level(loc, f, scene, st, px, py, err_cfg, level):
    """Locator.locate at a given level (it reads the level from f's gsd, so a finer level gets a gsd that maps to it)."""
    if level == level_of(f["gsd"]):
        return loc.locate(f, scene, st, px, py, err_cfg)
    real = PL.level_of
    PL.level_of = lambda g: level
    try:
        return loc.locate(f, scene, st, px, py, err_cfg)
    finally:
        PL.level_of = real


def _search_stoppable(loc, f, scene, st, px, py, err_cfg, level, remaining, margin=0.3):
    """Locator.locate's reported answer + B6 search (coarse/rankers/dino_tokens.py, Locator.locate), copied with one change: the versions run in
    chunks of one DINO batch, the clock is checked before each chunk, and the best version so far is kept. With no stop, the same versions
    are scored in the same order with the same code, so the answer equals the shipped search. The speed changes of Locator.locate apply here too:
    the store's tokens are made dense on the device (Store.dense), the map FFT keeps `corr_batch` versions per pass, and each chunk's new
    versions are correlated in one pass (correlate_many); `drop_blank` goes through Locator._embed. Only polarity_from="all" (the full search)."""
    err_cfg = err_cfg or {}
    self, dev = loc, loc.dev
    if self.cfg["polarity"] and self.cfg.get("polarity_from", "all") != "all":
        raise ValueError("search86 runs the full search: polarity_from must be 'all'")
    mpp = mpp_of(level)
    V, mu = st.V.to(dev), st.mean.to(dev)
    Mc = st.dense(dev)
    Mc -= mu[:, None, None]
    Mc /= Mc.norm(dim=0, keepdim=True).clamp(min=1e-12)
    fft, fft_valid = (PL.MapFFT(a, self.cfg["fft_cache"], self.cfg.get("corr_batch", 1)) for a in (Mc, V))
    nms = nms_cells(st.s, loc.cfg.get("nms_round", "floor"))
    img = load_frame(f["path"], f["cam"])
    north = scene.north_az(float(f["lat"]), float(f["lon"]))
    geo, nv = {}, [0]
    canvas = lambda dy=0.0, ds=1.0: canvas_of(f, img, north, mpp, self.ext.cell, err_cfg, dy, ds)

    def geometry(n):
        if n not in geo:
            geo[n] = self._geometry(st, n, px, py)
        return geo[n]

    def embed(jobs):
        nv[0] += len(jobs)
        return self._embed(jobs)

    def score(P, mk):
        Pc = PL._centre(P, mu)
        return Pc, mk, PL.correlate(Pc, mk, fft, fft_valid)

    def scores(jobs):
        """score() for each (P, mk), in order, fft.group versions per pass over the map's FFT."""
        for g in range(0, len(jobs), fft.group):
            Pcs = [PL._centre(P, mu) for P, _ in jobs[g:g + fft.group]]
            mks = [mk for _, mk in jobs[g:g + fft.group]]
            yield from zip(Pcs, mks, PL.correlate_many(Pcs, mks, fft, fft_valid))

    def answer(Pc, mk, S):
        xx, yy, allow = geometry(Pc.shape[-1])
        r = self._robust(Pc, mk, S, Mc, allow, Pc.shape[-1], nms)
        if r is None:
            return [], -1e9
        ix, iy, z = r
        k = self.cfg["n_out"]
        return PL.peak_coordinates(xx, yy, ix[:k], iy[:k]), z

    P, mk = embed([(*canvas(), False)])[0]
    reported = score(P, mk)
    pols = (False, True) if self.cfg["polarity"] else (False,)
    same = (0.0, 1.0, False)
    pool, best, stopped = [], None, False

    def hyp(pairs):
        nonlocal best, stopped
        keys = [(dy, ds, inv) for dy, ds in pairs for inv in pols]
        per = max(1, self.cfg["batch"] // len(pols))
        for c in range(0, len(pairs), per):
            if remaining() < margin:
                stopped = True
                break
            chunk = [k for k in keys if (k[0], k[1]) in pairs[c:c + per]]
            part = [k for k in chunk if k != same]
            cv = {p: canvas(*p) for p in pairs[c:c + per]}
            scored = scores(embed([(*cv[k[:2]], k[2]) for k in part]))        # in the order of `part`, so `chunk` order is kept below
            for k in chunk:
                Pc, mkh, Sh = reported if k == same else next(scored)
                _, _, allow = geometry(Pc.shape[-1])
                fin = Sh[allow & ~Sh.isnan()]
                if len(fin) < 2:
                    continue
                z = float((Sh.nan_to_num(-1e9).where(allow, torch.tensor(-1e9, device=dev)).max() - fin.mean()) / fin.std().clamp(min=1e-9))
                pool.append((z, *k))
                if best is None or z > best[0][0]:
                    best = pool[-1], (Pc, mkh, Sh)

    hyp([(float(dy), float(ds)) for dy in self.cfg["hyp_yaw"] for ds in self.cfg["hyp_scale"]])
    first = None
    if best is not None:
        first = answer(*best[1])
        b = best[0]
        if not stopped:
            hyp([(b[1] + ddy, b[2] * dds) for ddy in self.cfg["ref_yaw"] for dds in self.cfg["ref_scale"] if ddy or dds != 1.0])
    if best is None:
        sp, z = answer(*reported)
        return dict(spot=sp[0] if sp else None, spots=sp, z=z, hyp=None, stopped=stopped, first_pass=None, n_hyp=0, n_versions=nv[0])
    (z_, dy, ds, inv), winner = best
    sp, z = answer(*winner)
    return dict(spot=sp[0] if sp else None, spots=sp, z=z, hyp=dict(dyaw=dy, dscale=ds, inverted=inv, z_map=z_), stopped=stopped,
                first_pass=dict(spot=first[0][0] if first and first[0] else None, z=first[1] if first else None), n_hyp=len(pool), n_versions=nv[0])
