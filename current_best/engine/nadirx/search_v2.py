import time

import torch

from coarse.common import HIT_M, mpp_of
from coarse.photo import canvas_of, load_frame
from coarse.rankers import dino_tokens as PL
from coarse.rankers.tokcorr_v2 import MapFFTv2

SAME = (0.0, 1.0, False)


def _pass_size(n, base):
    base = max(1, int(base))
    return base + 1 if -(-n // (base + 1)) < -(-n // base) else base


class _Ctx:

    def __init__(self, loc, f, scene, st, px, py, level, n_hint):
        self.loc, self.dev, self.st, self.px, self.py, self.f = loc, loc.dev, st, px, py, f
        dev = self.dev
        self.mpp = mpp_of(level)
        self.V, self.mu = st.V.to(dev), st.mean.to(dev)
        Mc = st.dense(dev)
        Mc -= self.mu[:, None, None]
        Mc /= Mc.norm(dim=0, keepdim=True).clamp(min=1e-12)
        self.Mc = Mc
        self.group = _pass_size(n_hint, loc.cfg["corr_batch"])
        self.fft = MapFFTv2(Mc, self.group)
        self.fft_valid = MapFFTv2(self.V, self.group)
        self.nms = max(1, int(HIT_M / st.s))
        self.img = load_frame(f["path"], f["cam"])
        self.north = scene.north_az(float(f["lat"]), float(f["lon"]))
        self.geo, self.den, self.thr = {}, {}, {}
        self.nv = 0
        self._canv = {}

    def canvas(self, dy=0.0, ds=1.0):
        if (dy, ds) not in self._canv:
            self._canv[(dy, ds)] = canvas_of(self.f, self.img, self.north, self.mpp, self.loc.ext.cell, dy, ds)
        return self._canv[(dy, ds)]

    def embed(self, jobs):
        self.nv += len(jobs)
        return self.loc._embed(jobs)

    def geometry(self, n):
        if n not in self.geo:
            self.geo[n] = self.loc._geometry(self.st, n, self.px, self.py)
        return self.geo[n]

    def prepare(self, n):
        self.fft._prepare(n - 1)
        self.fft_valid._prepare(n - 1)

    def correlate(self, Pcs, mks, ids):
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

    def __init__(self):
        self.key = self.z = self.idx = self.tens = None

    def offer(self, idx, key, z, tens):
        if z is None:
            return
        if self.key is None or z > self.z or (z == self.z and idx < self.idx):
            self.key, self.z, self.idx, self.tens = key, z, idx, tens


def at_level_v2(loc, f, scene, st, px, py, level):
    if loc.cfg["search"] == "off":
        from nadirx import coarse as NC
        return NC._at_level.orig(loc, f, scene, st, px, py, level)
    return _exact_at_level(loc, f, scene, st, px, py, level)


def _exact_at_level(loc, f, scene, st, px, py, level):
    t0 = time.time()
    cfg = loc.cfg
    pols = (False, True)
    grid = [(float(dy), float(ds)) for dy in cfg["hyp_yaw"] for ds in cfg["hyp_scale"]]
    keys = [(dy, ds, inv) for dy, ds in grid for inv in pols]
    c = _Ctx(loc, f, scene, st, px, py, level, len({SAME, *keys}))
    c.prepare(c.canvas()[0].shape[0] // loc.ext.cell)
    out = dict(t_load=0.0)
    pos = {k: i for i, k in enumerate(keys)}
    order = [SAME] + [k for k in keys if k != SAME]
    held = {}
    zs, best = {}, _Best()

    def run(todo):
        emb = c.embed([(*c.canvas(*k[:2]), k[2]) for k in todo])
        t_emb = time.time()
        sides = [k[:2] for k in todo]
        seq = sorted(range(len(todo)), key=lambda i: sides.index(sides[i]))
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
        b = (best.z, *best.key)
        ref = [(b[1] + ddy, b[2] * dds) for ddy in cfg["ref_yaw"] for dds in cfg["ref_scale"] if ddy or dds != 1.0]
        rk = [(dy, ds, inv) for dy, ds in ref for inv in pols]
        if rk:
            new = [k for k in dict.fromkeys(rk) if k not in zs]
            base = len(keys)
            for i, k in reversed(list(enumerate(rk))):
                if k not in pos or pos[k] >= base:
                    pos[k] = base + i
            if new:
                run(new)
            for k in rk:
                if zs.get(k) is not None:
                    pool.append((zs[k], *k))
        key = best.key
        if key == SAME:
            sp, z = list(out["reported"]), out["z_reported"]
        else:
            sp, z = c.answer(*best.tens)
        out["searched"], out["z_searched"] = sp, z
        out["hyp"] = dict(dyaw=key[0], dscale=key[1], inverted=key[2], z_map=best.z)
    else:
        out["searched"], out["z_searched"], out["hyp"] = [], -1e9, None
    out["t_search"] = time.time() - t2
    out["n_hyp"], out["n_versions"] = len(pool), c.nv
    return out
