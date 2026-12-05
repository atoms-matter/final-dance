"""speed_v2 / search: drop-in versions of the coarse per-level search (nadirx.coarse._at_level) and of the fallback (_search_stoppable).

    at_level_v2(loc, f, scene, st, px, py, err_cfg, level, impl="orig" | "exact" | "warp", **opts)       same return dict as _at_level
    search_stoppable_v2(loc, f, scene, st, px, py, err_cfg, level, remaining, margin=0.3, impl=..., **opts)   same return dict as _search_stoppable

Nothing here is imported by the pipeline and no existing file is touched; "orig" calls the existing functions (the baseline).
Not built (listed in docs/speed_v2/search.md): "prefix" (V-C, 32-channel proxy) and "cheap86" (V-D).

VERSIONS (see the dict below): "exact" = V-A (R6 + R3), same answers as "orig" up to float rounding, always; the fallback is also identical when it
completes. "warp" (V-B) is not built (drift too large); only its tested geometry, token_grid / warp_tokens, is here.

Options (**opts), all with defaults that give the behaviour described:
    group      int | None   versions per pass over the map spectra. None = corr_batch, raised by one when that saves a pass (18 versions: 9, two full passes).
    fft_impl   str          "bmm" = dino_tokens.MapFFT (today); any impl of coarse.rankers.tokcorr_v2.MapFFTv2 ("planar", "half", ...) as an optional backend.
    reuse_out  bool         at_level_v2 only: return the z of every version it scored (and the tensors of the reported and best one) under "_reuse".
    reuse      dict | None  search_stoppable_v2 only: the "_reuse" of the main sweep, taken on the SAME crop / level / canvases (Coarse.search86 builds the
                            same crop as Coarse.locate, so it is). Versions in it are not scored again.
    order      "prior" | "grid"   search_stoppable_v2: likely headings first (|dyaw|, |log dscale| small) or today's grid order. The final answer is
                            the same either way when the search completes (ties are broken by grid position, as today).
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from coarse.common import HIT_M, mpp_of, nms_cells
from coarse.photo import canvas_of, load_frame
from coarse.rankers import dino_tokens as PL

VERSIONS = {
    "orig": ("exact", "the existing _at_level / _search_stoppable (baseline)"),
    "exact": ("exact", "V-A: reported version fused with the sweep (full passes, DINO batched by canvas size), one mask correlation per canvas, "
                       "no second re-rank when the reported version wins; fallback reuses the main sweep's versions, batches by scale, likely headings first"),
    "warp": ("changes", "V-B NOT BUILT: the drift table (tools/v2/warp_drift.py) gave mean cosine 0.75 at 10 deg, below the 0.9 gate; token_grid / warp_tokens "
                        "(the geometry, tested) are kept for a later try"),
}
SAME = (0.0, 1.0, False)


# ------------------------------------------------------------------------------------------------------------------------------------
# shared machinery
# ------------------------------------------------------------------------------------------------------------------------------------
def _pass_size(n, base, group=None):
    """Versions per pass: `group` if given, else corr_batch, raised by one if that saves a pass (18 versions: 8 -> 3 passes, 9 -> 2)."""
    if group:
        return int(group)
    base = max(1, int(base))
    return base + 1 if -(-n // (base + 1)) < -(-n // base) else base


def _make_fft(M, cache, group, impl):
    if impl in (None, "bmm"):
        return PL.MapFFT(M, cache, group)
    from coarse.rankers.tokcorr_v2 import MapFFTv2
    return MapFFTv2(M, impl=impl, cache=cache, group=group)


class _Ctx:
    """What Locator.locate and _search_stoppable both set up: the centred dense map crop, its two FFT objects, the canvas source, the helpers."""

    def __init__(self, loc, f, scene, st, px, py, err_cfg, level, group=None, fft_impl="bmm", n_hint=18):
        self.loc, self.dev, self.st, self.px, self.py, self.f, self.err_cfg = loc, loc.dev, st, px, py, f, err_cfg or {}
        dev = self.dev
        self.mpp = mpp_of(level)
        self.V, self.mu = st.V.to(dev), st.mean.to(dev)
        Mc = st.dense(dev)
        Mc -= self.mu[:, None, None]
        Mc /= Mc.norm(dim=0, keepdim=True).clamp(min=1e-12)
        self.Mc = Mc
        self.group = _pass_size(n_hint, loc.cfg.get("corr_batch", 1), group)
        self.fft = _make_fft(Mc, loc.cfg["fft_cache"], self.group, fft_impl)
        self.fft_valid = _make_fft(self.V, loc.cfg["fft_cache"], self.group, fft_impl)
        self.nms = nms_cells(st.s, loc.cfg.get("nms_round", "floor"))
        self.img = load_frame(f["path"], f["cam"])
        self.north = scene.north_az(float(f["lat"]), float(f["lon"]))
        self.geo, self.den, self.thr = {}, {}, {}
        self.nv = 0
        self._canv = {}

    def canvas(self, dy=0.0, ds=1.0):
        if (dy, ds) not in self._canv:
            self._canv[(dy, ds)] = canvas_of(self.f, self.img, self.north, self.mpp, self.loc.ext.cell, self.err_cfg, dy, ds)
        return self._canv[(dy, ds)]

    def embed(self, jobs):
        self.nv += len(jobs)
        return self.loc._embed(jobs)

    def geometry(self, n):
        if n not in self.geo:
            self.geo[n] = self.loc._geometry(self.st, n, self.px, self.py)
        return self.geo[n]

    def prepare(self, n):
        """Tile layout of a kernel of side n, exactly as the first (reported-only) pass of Locator.locate sets it."""
        self.fft._prepare(n - 1)
        self.fft_valid._prepare(n - 1)

    def correlate(self, Pcs, mks, ids):
        """PL.correlate_many for one pass, with one mask correlation per distinct canvas (ids[i] names the canvas of version i; same id = same mask)."""
        need = []
        for m, i in zip(mks, ids):
            if i not in self.den and i not in [j for j, _ in need]:
                need.append((i, m))
        if need:
            for (i, m), den in zip(need, self.fft_valid.many([m for _, m in need])):
                self.den[i] = den.round()
                self.thr[i] = max(PL.MIN_CELLS, 0.5 * m.sum().item())
        out = []
        for S, i in zip(self.fft.many([P * m for P, m in zip(Pcs, mks)]), ids):
            den = self.den[i]
            S = S / den.clamp(min=1)
            S[den < self.thr[i]] = float("nan")
            out.append(S)
        return out

    def score_stream(self, items):
        """items: [(P, mk, id)] -> yields (Pc, mk, S) in the same order, `group` versions per pass over the map spectra."""
        for g in range(0, len(items), self.group):
            part = items[g:g + self.group]
            Pcs = [PL._centre(P, self.mu) for P, _, _ in part]
            mks = [mk for _, mk, _ in part]
            yield from zip(Pcs, mks, self.correlate(Pcs, mks, [i for _, _, i in part]))

    def zmap(self, Pc, Sh):
        _, _, allow = self.geometry(Pc.shape[-1])
        fin = Sh[allow & ~Sh.isnan()]
        if len(fin) < 2:
            return None
        return float((Sh.nan_to_num(-1e9).where(allow, torch.tensor(-1e9, device=self.dev)).max() - fin.mean()) / fin.std().clamp(min=1e-9))

    def answer(self, Pc, mk, S):
        n = Pc.shape[-1]
        xx, yy, allow = self.geometry(n)
        r = self.loc._robust(Pc, mk, S, self.Mc, allow, n, self.nms)
        if r is None:
            return [], -1e9
        ix, iy, z = r
        k = self.loc.cfg["n_out"]
        return [(float(xx[b, a]), float(yy[b, a])) for a, b in zip(ix[:k].tolist(), iy[:k].tolist())], z


class _Best:
    """First maximum in the original visiting order: a version replaces the best if its z is larger, or equal and it comes earlier in that order."""

    def __init__(self):
        self.key = self.z = self.idx = self.tens = None

    def offer(self, idx, key, z, tens):
        if z is None:
            return
        if self.key is None or z > self.z or (z == self.z and idx < self.idx):
            self.key, self.z, self.idx, self.tens = key, z, idx, tens


def _orig_funcs():
    from nadirx import coarse as NC
    a, s = NC._at_level, NC._search_stoppable
    return getattr(a, "orig", a), getattr(s, "orig", s)      # nadirx/speed_v2.py swaps these names for v2 wrappers that keep the originals as .orig


def _fused_ok(loc):
    c = loc.cfg
    return c["search"] != "off" and (not c["polarity"] or c.get("polarity_from", "all") == "all")


# ------------------------------------------------------------------------------------------------------------------------------------
# per-level search
# ------------------------------------------------------------------------------------------------------------------------------------
def at_level_v2(loc, f, scene, st, px, py, err_cfg, level, impl="exact", **opts):
    if impl == "orig":
        return _orig_funcs()[0](loc, f, scene, st, px, py, err_cfg, level)
    if impl not in VERSIONS:
        raise ValueError(f"impl {impl!r} not in {sorted(VERSIONS)}")
    if not _fused_ok(loc):
        # search "off" (the level L-1 reported-only locator) and polarity_from != "all" keep today's code: nothing to fuse there
        return _orig_funcs()[0](loc, f, scene, st, px, py, err_cfg, level)
    if impl == "warp":
        raise NotImplementedError("impl='warp' is not built: the token drift at 10 deg is too large (docs/speed_v2/search.md)")
    return _exact_at_level(loc, f, scene, st, px, py, err_cfg, level, **opts)


def _exact_at_level(loc, f, scene, st, px, py, err_cfg, level, group=None, fft_impl="bmm", reuse_out=False, **unused):
    t0 = time.time()
    cfg = loc.cfg
    pols = (False, True) if cfg["polarity"] else (False,)
    grid = [(float(dy), float(ds)) for dy in cfg["hyp_yaw"] for ds in cfg["hyp_scale"]]
    keys = [(dy, ds, inv) for dy, ds in grid for inv in pols]
    c = _Ctx(loc, f, scene, st, px, py, err_cfg, level, group, fft_impl, n_hint=len({SAME, *keys}))
    c.prepare(c.canvas()[0].shape[0] // loc.ext.cell)      # the tile layout of the reported version, as in Locator.locate
    out = dict(t_load=0.0)
    pos = {k: i for i, k in enumerate(keys)}
    order = [SAME] + [k for k in keys if k != SAME]            # SAME is correlated with the sweep, in the same passes
    held = {}                                                   # key -> (Pc, mk, S) for the reported version only (the best is held by `best`)
    zs, best = {}, _Best()

    def run(todo):
        """Embed `todo` versions (one DINO call per canvas size, batch cfg), correlate them in full passes grouped by canvas, offer to best."""
        emb = c.embed([(*c.canvas(*k[:2]), k[2]) for k in todo])
        t_emb = time.time()
        sides = [k[:2] for k in todo]
        seq = sorted(range(len(todo)), key=lambda i: sides.index(sides[i]))     # stable: versions of one canvas side by side
        items = [(*emb[i], sides[i]) for i in seq]
        for i, (Pc, mk, S) in zip(seq, c.score_stream(items)):
            k = todo[i]
            z = c.zmap(Pc, S)
            zs[k] = z
            if k == SAME:
                held[SAME] = (Pc, mk, S)
            if k in pos:
                best.offer(pos[k], k, z, (Pc, mk, S))
        return t_emb

    t_emb = run(order)
    out["t_tokens"] = t_emb - t0
    t1 = time.time()
    out["reported"], out["z_reported"] = c.answer(*held[SAME])
    out["t_reported"] = time.time() - t1
    t2 = time.time()
    pool = [(zs[k], *k) for k in keys if zs.get(k) is not None]
    if pool:
        b = (best.z, *best.key)                       # the first maximum in grid order, as hyp() keeps it
        ref = [(b[1] + ddy, b[2] * dds) for ddy in cfg["ref_yaw"] for dds in cfg["ref_scale"] if ddy or dds != 1.0]
        rk = [(dy, ds, inv) for dy, ds in ref for inv in pols]
        if rk:
            new = [k for k in dict.fromkeys(rk) if k not in zs]
            base = len(keys)
            for i, k in reversed(list(enumerate(rk))):
                if k not in pos or pos[k] >= base:
                    pos[k] = base + i                                           # a repeated key keeps its first position
            if new:
                run(new)
            for k in rk:
                if zs.get(k) is not None:
                    pool.append((zs[k], *k))
        key = best.key
        if key == SAME:
            sp, z = list(out["reported"]), out["z_reported"]        # the same call on the same tensors: reuse instead of re-running
        else:
            sp, z = c.answer(*best.tens)
        out["searched"], out["z_searched"] = sp, z
        out["hyp"] = dict(dyaw=key[0], dscale=key[1], inverted=key[2], z_map=best.z)
    else:
        out["searched"], out["z_searched"], out["hyp"] = [], -1e9, None
    out["t_search"] = time.time() - t2
    out["n_hyp"], out["n_versions"] = len(pool), c.nv
    if reuse_out:
        out["_reuse"] = dict(z=dict(zs), tensors={k: v for k, v in (({SAME: held[SAME]}) | ({best.key: best.tens} if best.key else {})).items()})
    return out


# ------------------------------------------------------------------------------------------------------------------------------------
# fallback
# ------------------------------------------------------------------------------------------------------------------------------------
def search_stoppable_v2(loc, f, scene, st, px, py, err_cfg, level, remaining, margin=0.3, impl="exact", **opts):
    if impl == "orig":
        return _orig_funcs()[1](loc, f, scene, st, px, py, err_cfg, level, remaining, margin)
    if impl != "exact":
        raise ValueError(f"search_stoppable_v2 builds 'orig' and 'exact' only (not {impl!r}); 'prefix' / 'cheap86' are not built")
    return _exact_stoppable(loc, f, scene, st, px, py, err_cfg, level, remaining, margin, **opts)


def _exact_stoppable(loc, f, scene, st, px, py, err_cfg, level, remaining, margin, group=None, fft_impl="bmm", reuse=None, order="prior", **unused):
    cfg = loc.cfg
    if cfg["polarity"] and cfg.get("polarity_from", "all") != "all":
        raise ValueError("search86 runs the full search: polarity_from must be 'all'")
    c = _Ctx(loc, f, scene, st, px, py, err_cfg, level, group, fft_impl, n_hint=len(cfg["hyp_yaw"]) * len(cfg["hyp_scale"]) * (2 if cfg["polarity"] else 1))
    pols = (False, True) if cfg["polarity"] else (False,)
    z_of = dict((reuse or {}).get("z", {}))                   # key -> z (None = unscorable) of versions already scored on this crop
    tens_of = dict((reuse or {}).get("tensors", {}))          # key -> (Pc, mk, S) held from there
    best, stopped = _Best(), False
    c.prepare(c.canvas()[0].shape[0] // loc.ext.cell)         # the tile layout of the reported version, as in _search_stoppable

    def fetch(k):
        """(Pc, mk, S) of version k: held, or scored now (one DINO image, one pass)."""
        if k not in tens_of:
            (P, mk), = c.embed([(*c.canvas(*k[:2]), k[2])])
            tens_of[k] = next(c.score_stream([(P, mk, k[:2])]))
        return tens_of[k]

    def stage(pairs, base):
        """One grid (the main one or the refinement): keys in today's order, scored in prior / scale-grouped order, offered by today's order."""
        nonlocal stopped
        keys = [(dy, ds, inv) for dy, ds in pairs for inv in pols]
        idx = {}
        for i, k in reversed(list(enumerate(keys))):
            idx[k] = base + i                                     # a repeated key keeps its first position
        for k in idx:
            if k in z_of:
                best.offer(idx[k], k, z_of[k], tens_of.get(k))    # versions known from the main sweep
        todo = [k for k in dict.fromkeys(keys) if k not in z_of]
        groups = {}
        for k in todo:
            groups.setdefault(k[1], []).append(k)
        if order == "prior":
            prio = lambda k: abs(k[0]) / 10.0 + abs(math.log(k[1])) / math.log(1.07)
            glist = sorted(groups.values(), key=lambda g: min(prio(k) for k in g))
            glist = [sorted(g, key=lambda k: (prio(k), abs(k[0]), k[0], k[2])) for g in glist]
        else:
            glist = list(groups.values())
        buf = []                                                       # embedded versions waiting for a full correlation pass

        def flush(n):
            while len(buf) >= max(n, 1):
                part, buf[:] = buf[:c.group], buf[c.group:]
                for (k, _, _, _), (Pc, mk, S) in zip(part, c.score_stream([(P, m, i) for _, P, m, i in part])):
                    z_of[k] = c.zmap(Pc, S)
                    if k == SAME:
                        tens_of[k] = (Pc, mk, S)
                    best.offer(idx[k], k, z_of[k], (Pc, mk, S))

        for g in glist:
            for a in range(0, len(g), cfg["batch"]):
                if remaining() < margin:
                    stopped = True
                    flush(1)                                           # what was embedded is scored, as today
                    return keys
                chunk = g[a:a + cfg["batch"]]
                emb = c.embed([(*c.canvas(*k[:2]), k[2]) for k in chunk])
                buf.extend((k, P, mk, k[:2]) for k, (P, mk) in zip(chunk, emb))
                flush(c.group)                                         # DINO batches are per canvas size, passes are always full
        flush(1)
        return keys

    first = None
    grid = [(float(dy), float(ds)) for dy in cfg["hyp_yaw"] for ds in cfg["hyp_scale"]]
    keys1 = stage(grid, 0)
    pool_n = sum(1 for k in keys1 if z_of.get(k) is not None)
    if best.key is not None:
        first = c.answer(*(best.tens if best.tens is not None else fetch(best.key)))
        b = (best.z, *best.key)
        if not stopped:
            ref = [(b[1] + ddy, b[2] * dds) for ddy in cfg["ref_yaw"] for dds in cfg["ref_scale"] if ddy or dds != 1.0]
            keys2 = stage(ref, len(keys1))
            pool_n += sum(1 for k in keys2 if z_of.get(k) is not None)
    if best.key is None:
        sp, z = c.answer(*fetch(SAME))
        return dict(spot=sp[0] if sp else None, spots=sp, z=z, hyp=None, stopped=stopped, first_pass=None, n_hyp=0, n_versions=c.nv)
    key = best.key
    sp, z = c.answer(*(best.tens if best.tens is not None else fetch(key)))
    return dict(spot=sp[0] if sp else None, spots=sp, z=z, hyp=dict(dyaw=key[0], dscale=key[1], inverted=key[2], z_map=best.z), stopped=stopped,
                first_pass=dict(spot=first[0][0] if first and first[0] else None, z=first[1] if first else None), n_hyp=pool_n, n_versions=c.nv)


# ------------------------------------------------------------------------------------------------------------------------------------
# V-B: the warp geometry only (the version itself is not built)
# ------------------------------------------------------------------------------------------------------------------------------------
def token_grid(n0, n1, dy, ds, cell=14):
    """grid_sample grid (1, n1, n1, 2) that maps the centre of each token of an n1 x n1 TARGET canvas into an n0 x n0 SOURCE token map.
    Target canvas = source canvas under: rotation by `dy` degrees about the canvas centre (the nadir point) and scale by `ds` (coarse.photo.rectify with
    yaw + dy and height * ds: q1 - c1 = ds * R(dy) (q0 - c0), R = [[cos, -sin], [sin, cos]] acting on (x right, y down) pixels). Hence source pixel
    = c0 + R(-dy) (p - c1) / ds. Normalised for align_corners=False, so token centres sit at (j + 0.5) / n0 * 2 - 1."""
    a = math.radians(dy)
    ca, sa = math.cos(a), math.sin(a)
    t = (torch.arange(n1, dtype=torch.float64) + 0.5) * cell - n1 * cell / 2          # target pixel offsets from the target centre
    py_, px_ = torch.meshgrid(t, t, indexing="ij")
    sx = (ca * px_ + sa * py_) / ds                                                  # R(-dy) (x, y) = (c x + s y, -s x + c y)
    sy = (-sa * px_ + ca * py_) / ds
    N0 = n0 * cell
    return torch.stack([sx / (N0 / 2), sy / (N0 / 2)], -1).float()[None]              # offsets from the source centre, in half-canvas units


def warp_tokens(X, dy, ds, n1, cell=14, mode="bilinear"):
    """X (C, n0, n0) token map of the source canvas -> (C, n1, n1) tokens of the (dy, ds) canvas, resampled; cells whose source lies outside are 0."""
    g = token_grid(X.shape[-1], n1, dy, ds, cell).to(X.device)
    return F.grid_sample(X[None], g, mode=mode, align_corners=False, padding_mode="zeros")[0]


def warp_mask(mk, dy, ds, n1, cell=14):
    """Source valid-token mask (1, n0, n0) -> mask warped to the target grid (1, n1, n1), values in [0, 1]."""
    return warp_tokens(mk, dy, ds, n1, cell)
