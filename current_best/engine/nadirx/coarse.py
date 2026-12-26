import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from coarse import common as CM, fusion, photo as PH
from coarse.common import HIT_M, PRIOR_M, level_of, mpp_of
from coarse.map_reader import Pan
from coarse.photo import canvas_of, load_frame, reach
from coarse.rankers import cfog as CF, descriptors as DS, dino_tokens as PL
from nadirx.trained.boq_model import TrainedBoQ
from nadirx.trained.megaloc_model import TrainedMegaLoc

SWEEP = dict(hyp_yaw=[-10, 0, 10], hyp_scale=[0.93, 1.0, 1.07], ref_yaw=[0], ref_scale=[1.0], search="always")
DEPTH, N_OUT = 20, 30
EDGE = ("cfog_fine", "cfog_coarse", "struct")


class MapPan(Pan):

    def __init__(self, path, lo, hi):
        self.path, self._s = str(path), {}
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
    C = min(int(m["C"]), int(PL.DEFAULTS["dims"]))
    M = torch.empty((C, h, w), dtype=torch.float16, device=dev)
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

    def __init__(self, ext, heads, dev, boq_ckpt, mega_ckpt, read_threads=4):
        super().__init__(ext, heads, dev)
        self.read_threads = max(1, int(read_threads))
        cb = torch.load(boq_ckpt, map_location="cpu", weights_only=False)
        c = cb["cfg"]
        self.tb = TrainedBoQ(ext, heads, c["first"], c["lora_from"], c["r"], c["alpha"]).to(dev).eval()
        assert not self.tb.load_state_dict(cb["trained"], strict=False).unexpected_keys
        cm = torch.load(mega_ckpt, map_location="cpu", weights_only=False)
        self.tm = TrainedMegaLoc(ext, heads, cm["r"], cm["alpha"]).to(dev).eval()
        assert not self.tm.load_state_dict(cm["trained"], strict=False).unexpected_keys
        assert self.tb.first == PL.SHARED_BLOCKS, "trained BoQ must start after the shared blocks"
        if str(dev).startswith("cuda"):
            for mod in (self.tb, self.tm):
                PL.half_weights(mod)
        del heads.boq_blocks, heads.mega_blocks, heads.boq, heads.mega, heads.norm
        if dev == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def embed(self, a):
        x = F.interpolate(self.ext.prep(a.to(self.dev)), size=(DS.WIN, DS.WIN), mode="bilinear", antialias=True)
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

    def similarity(self, d, px, py, qb, qm):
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
        with ThreadPoolExecutor(self.read_threads) as ex:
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


def quantize_bank(d, src=None):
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
    fusion.DEPTH, fusion.N_OUT = DEPTH, N_OUT
    return fusion.fuse({**{m: answers[m] for m in EDGE + ("desc",)}, "tokens": tokens}, *fusion.radii(gsd, side))[0]


def add_looks(q, d, dirs, z, top_z):
    if not q:
        return q
    x, y = q[0]
    assert len(dirs) == 4, "looks_dirs needs 4 directions"
    lk = [(x + d * e / math.hypot(e, n), y + d * n / math.hypot(e, n)) for e, n in dirs]
    if z is not None and z >= float(top_z):
        return [q[0], *lk]
    return (q[:5] + lk + q[5:])[:30]


def q1(sweep, reported, answers, gsd, side, z, fuse_below):
    W = wrrf(answers, reported, gsd, side)
    if z is not None and z < float(fuse_below) and W:
        top = pick([(W, 1), (sweep[:1], 1), (W, 3)])
    else:
        top = pick([(sweep, 1), (W, 4)])
    return pick([(top, 5), (W, 30)], 30)


def info_frac(canvas, mask_cells, cell, tau):
    x = torch.from_numpy(canvas.astype(np.float32))[None, None]
    mu = F.avg_pool2d(x, cell)
    sd = (F.avg_pool2d(x * x, cell) - mu * mu).clamp(min=0).sqrt()
    info = (sd >= float(tau)).float()[0]
    mk = mask_cells.cpu()
    return float((mk * info).sum()) / float(mk.sum().clamp(min=1))


W_SHA256 = "3d2b9e4a8b5f76a21b0fd50fe5161df61c6bcbe197d6791774d5d7704933466d"


def photo_lora_path(cfg, log=print):
    name = str(cfg["coarse_photo_lora"])
    p = Path(name) if Path(name).is_absolute() or "/" in name else Path(cfg["models"]) / name
    if not p.exists() and p.name == "coarse_photo_lora.pt":
        p = Path(__file__).resolve().parent.parent / "weights" / p.name
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    log(f"COARSE photo LoRA = {p} sha256 {h[:16]}")
    assert h == W_SHA256, f"{p}: sha256 {h[:16]} is not coarse adapter W ({W_SHA256[:16]})"
    return str(p)


class Coarse:
    def __init__(self, cfg, dev="cuda", log=print):
        self.cfg, self.dev, self.log = cfg, dev, log
        torch.manual_seed(cfg.get("seed", 42))
        PH.configure(cfg)                                   # audit 5 Dec flags canvas_exact / canvas_antialias / valid_from_mask
        CM.NMS["mode"] = str(cfg.get("nms_round", "floor"))  # audit 5 Dec flag nms_round (tokens, CFOG, desc)
        pre = Path(cfg["preprocess"])
        self.store = pre / "tokens_stock"
        photo = photo_lora_path(cfg, log)
        self.ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], dev, photo_lora=photo)
        heads = DS.Heads(self.ext, cfg["heads_dir"], dev)
        self.desc = Desc(self.ext, heads, dev, cfg["boq_ckpt"], cfg["mega_ckpt"])
        self.cf = CF.Cfog(dev, fused=True)
        lohi = json.load(open(Path(cfg["preprocess"]) / "coarse_lohi.json"))
        self.scene = MapPan(cfg["map"], lohi["lo"], lohi["hi"])
        self.facet = PL.DEFAULTS["facet"]
        pcas = {self.facet: self.store_pca(dev)}
        mu_, V_ = pcas[self.facet][0], pcas[self.facet][1]
        if V_ is not None and V_.shape[1] > PL.DEFAULTS["dims"]:
            pcas[self.facet] = (mu_, V_[:, :PL.DEFAULTS["dims"]].contiguous()) + tuple(pcas[self.facet][2:])
        self._built = token_levels(self.store, pcas[self.facet])
        speed = dict(corr_batch=int(cfg["corr_batch"]), drop_blank=cfg["drop_blank"], invert_photo_only=bool(cfg.get("invert_photo_only", False)))
        self.loc_sweep = PL.Locator(self.ext, pcas, self.facet, dev, {**SWEEP, **speed})
        self.loc_rep = PL.Locator(self.ext, pcas, self.facet, dev, dict(search="off", **speed))
        self.bank = pre / "bank"
        self.cfog_dir = pre / "cfog"
        self.bank_missing = self.check_bank(pre)

    def store_pca(self, dev):
        """audit 5 Dec: the stock PCA, checked. A map-wide store keeps it at tokens_stock/pca.pt; otherwise the lowest level's (by number, not
        by name: sorted() put L10 before L2). Every level's pca.pt must hold the same tensors, else the store mixes PCA spaces: stop loudly."""
        lv = sorted((p for p in self.store.glob("L*/pca.pt") if p.parent.name[1:].isdigit()), key=lambda p: int(p.parent.name[1:]))
        root = self.store / "pca.pt"
        assert lv or root.exists(), f"no stock token store (pca.pt) under {self.store}"
        ref_p = root if root.exists() else lv[0]
        ref = torch.load(ref_p, map_location="cpu")
        bad = [p.parent.name for p in lv if not PL.same_pca(ref, torch.load(p, map_location="cpu"))]
        assert not bad, f"{self.store}: levels {bad} hold a different PCA from {ref_p} (mixed PCA spaces): rebuild the token store"
        self.log(f"stock PCA {ref_p} (checked equal on {len(lv)} level(s))")
        return PL.Store.load_pca(ref_p.parent, dev)

    def check_bank(self, pre):
        """audit 5 Dec: say at start-up if a bank side the preprocessing meant to build has no meta.json, and what dtype each side is stored in
        (the board was described as 5.6 GB where the int8 bank is 3.1 GB). A frame needing a missing side runs without BoQ / MegaLoc."""
        man = json.load(open(pre / "manifest.json")) if (pre / "manifest.json").exists() else {}
        want = man.get("sides") or sorted(int(p.name) for p in self.bank.glob("*") if p.name.isdigit())
        bad = [s for s in want if not (self.bank / str(s) / "meta.json").exists()]
        for s in want:
            q = self.bank / str(s) / "boq_0_0.npy"
            if q.exists():
                dt = np.load(q, mmap_mode="r").dtype
                gb = sum(p.stat().st_size for p in (self.bank / str(s)).glob("*.npy")) / 1e9
                self.log(f"bank {s} m: {dt}, {gb:.2f} GB" + ("" if dt == np.int8 else " (WARNING: not int8, not the tested bank)"))
        if bad:
            self.log(f"BANK MISSING: sides {bad} m have no meta.json under {self.bank}; frames that need them run without BoQ / MegaLoc")
        return bad

    def _crop(self, f, level, px, py, loc=None):
        if self.cfg.get("crop_scale", "defaults") == "locator" and loc is not None:
            # audit 5 Dec: sized for this locator's own largest photo scale (1.07 for the sweep, 1.0 for reported only), not the 86-version 1.2075
            c = loc.cfg
            top = 1.0 if c.get("search") == "off" else max(c["hyp_scale"]) * max(c["ref_scale"])
        else:
            top = max(PL.DEFAULTS["hyp_scale"]) * max(PL.DEFAULTS["ref_scale"])
        far = reach(f, mpp_of(level), self.ext.cell, top)
        return load_crop(self.store / f"L{level}", px, py, PRIOR_M + min(2000.0, far), self.dev)

    def _ranker_failed(self, out, answers, name, keys, exc):
        for k in keys:
            answers[k], out[f"z_{k}"] = [], None
        out[f"{name}_error"] = f"{type(exc).__name__}: {exc}"[:200]
        self.log(f"{name} ranker failed, the frame goes on without it: {out[f'{name}_error']}")
        if self.dev == "cuda":
            torch.cuda.empty_cache()

    def levels(self, f):
        L = level_of(f["gsd"])
        if L not in self._built:
            L2 = min(self._built, key=lambda b: abs(b - L))
            self.log(f"token level L{L} not built: using L{L2}")
            L = L2
        use_finer = L - 1 in self._built and f["h"] < float(self.cfg["finer_below_m"])
        rep = [L, L - 1] if use_finer else [L]
        return L, rep

    @torch.no_grad()
    def locate(self, f, px, py, on_tokens):
        t0 = time.time()
        out = dict(t={})
        L, rep_levels = self.levels(f)
        reported_lists = []
        sweep, z_sweep, z_rep = [], -1e9, -1e9
        for lev in rep_levels:
            st = self._crop(f, lev, px, py, self.loc_sweep if lev == L else self.loc_rep)
            if st is None:
                continue
            if lev == L:
                r = _at_level(self.loc_sweep, f, self.scene, st, px, py, lev)
                sweep = r.get("searched") or r.get("reported") or []
                z_sweep = r.get("z_searched") if r.get("searched") else r.get("z_reported", -1e9)
                z_rep = r.get("z_reported", -1e9)
                out["hyp"] = r.get("hyp")
            else:
                r = _at_level(self.loc_rep, f, self.scene, st, px, py, lev)
            reported_lists.append(r.get("reported") or [])
            out["n_versions"] = out.get("n_versions", 0) + (r.get("n_versions") or 0)
            del st
        out["t"]["tokens"] = time.time() - t0
        reported = merge_levels(reported_lists) if reported_lists else []
        if self.dev == "cuda":
            torch.cuda.empty_cache()
        try:
            on_tokens(sweep)
        except Exception as exc:
            out["early_fine_err"] = f"{type(exc).__name__}: {exc}"[:200]
        t1 = time.time()
        answers = {}
        # audit 5 Dec: a missing / damaged bank or CFOG file, or an error inside the ranker, costs that ranker for this frame, not the frame
        # (it used to raise out of locate: the worker reported an engine error and the frame scored no_match)
        try:
            for name, (spots, z) in self.desc.locate(f, self.scene, self.bank, px, py).items():
                answers[name], out[f"z_{name}"] = spots, z
        except Exception as exc:
            self._ranker_failed(out, answers, "desc", ("boq", "megaloc", "desc"), exc)
        out["t"]["desc"] = time.time() - t1
        t2 = time.time()
        try:
            for name, (spots, z) in self.cf.locate(f, self.scene, self.cfog_dir, px, py).items():
                answers[name], out[f"z_{name}"] = spots, z
        except Exception as exc:
            self._ranker_failed(out, answers, "cfog", EDGE, exc)
        out["t"]["cfog"] = time.time() - t2
        side = DS.Descriptors.side_of(f)
        cfg = self.cfg
        out.update(q1=add_looks(q1(sweep, reported, answers, f["gsd"], side, z_sweep, cfg["rank1_fusion_below_z"]), float(cfg["looks_m"]),
                                cfg["looks_dirs"], z_sweep, cfg["looks_top_z"]), sweep=sweep, reported=reported, z_sweep=z_sweep, z_reported=z_rep,
                   lists=answers, side=side, level=L, rep_levels=rep_levels)
        img = load_frame(f["path"], f["cam"])
        cv, mk = canvas_of(f, img, self.scene.north_az(float(f["lat"]), float(f["lon"])), mpp_of(L), self.ext.cell)
        cells = (F.avg_pool2d(torch.from_numpy(mk.astype(np.float32))[None, None], self.ext.cell) >= PL.CELL_VALID).float()[0]
        out["info_frac"] = info_frac(cv, cells, self.ext.cell, cfg["flat_tau"])
        out["t"]["total"] = time.time() - t0
        return out

    @torch.no_grad()
    def warm(self):
        dev, n = self.dev, 33 * self.ext.cell
        x = torch.full((self.loc_sweep.cfg["batch"], 1, n, n), 128, dtype=torch.uint8, device=dev)
        v = torch.ones((len(x), 1, n, n), device=dev)
        self.ext(x)
        self.ext(x, valid=v, ring=int(self.loc_sweep.cfg["drop_blank"]))
        M = F.normalize(torch.randn(16, 300, 300, device=dev), dim=0)
        fft, fv = PL.MapFFT(M, self.loc_sweep.cfg["corr_batch"]), PL.MapFFT(torch.ones(1, 300, 300, device=dev), self.loc_sweep.cfg["corr_batch"])
        K = [F.normalize(torch.randn(16, 33, 33, device=dev), dim=0)] * 2
        S = PL.correlate_many(K, [torch.ones(1, 33, 33, device=dev)] * 2, fft, fv)[0]
        PL.peaks(S, torch.ones_like(S, dtype=torch.bool), 20, 10)
        PL.peaks(S, torch.ones_like(S, dtype=torch.bool), 4, 10)
        self.desc.embed(torch.full((1, 1, 256, 256), 128, dtype=torch.uint8))
        g = torch.from_numpy(np.random.default_rng(0).integers(0, 255, (400, 400), dtype=np.uint8)).to(dev)
        q, mk = g[100:220, 120:260], torch.ones(120, 140, device=dev)
        for feat in (CF.cfog, CF.structural):
            if self.cf.fused:
                fm, sq = CF.FUSED[feat](g, True)
                Fm, Fsq, shape = CF.map_fft(fm, sq)
                CF.masked_ncc_fused(Fm, Fsq, shape, CF.FUSED[feat](q, False)[0], mk, 400, 400)
            else:
                Fm, Fsq, shape = CF.map_fft(feat(g))
                CF.masked_ncc(Fm, Fsq, shape, feat(q), mk, 400, 400)
        if dev == "cuda":
            torch.cuda.empty_cache()


def _at_level(loc, f, scene, st, px, py, level):
    # audit 5 Dec: the level is passed to the locator (this used to swap PL.level_of for the whole process while the early-fine thread runs)
    return loc.locate(f, scene, st, px, py, level=level)
