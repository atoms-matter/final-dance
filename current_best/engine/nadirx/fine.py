import copy
import hashlib
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from nadirx import fine_speed as FS
from nadirx.config import FINE

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "fine_bs" / "scripts", ROOT / "fine_bs"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def utm_lon0(path):
    import rasterio
    with rasterio.open(path) as s:
        e = s.crs.to_epsg()
    if not e or not (32601 <= e <= 32660 or 32701 <= e <= 32760):
        raise SystemExit(f"map CRS EPSG:{e} is not a UTM zone: fine matching would place answers wrongly")
    return (e % 100) * 6 - 183


def make(ref, s250, minima_repo, over, speed, dem_dir=None, log=print, s250_high=None):
    name = sorted(os.listdir(Path(ref) / "reference_map"))[0]
    tif = Path(ref) / "reference_map" / name / "ref.tif"
    os.environ["NADIR_UTM_LON0"] = str(utm_lon0(tif))
    import rasterio
    with rasterio.open(tif) as s:
        os.environ["NADIR_UTM_SOUTH"] = "1" if 32701 <= s.crs.to_epsg() <= 32760 else "0"
    os.environ["NADIR_MINIMA_CKPT"] = str(s250)
    os.environ.setdefault("MINIMA_REPO", str(minima_repo))
    from nadir import ir_engine as IE

    class FineChain(IE.Engine):
        def __init__(self, reference, config):
            import match_edm as me
            import match_minima as mm
            self.cfg = dict(config)
            self.me, self.mm = me, mm
            self.T, self.tid = pd.DataFrame(), []
            self.map = IE.thermal.ThermalMap(str(reference), self.cfg["map_name"])
            self._fine_source(reference)
            self.tmp = tempfile.mkdtemp(prefix="nadirx_fine_")
            self._ref, self._tl = str(reference), threading.local()
            self.pool = ThreadPoolExecutor(max_workers=3)
            self.match = mm.load_matcher(self.cfg["minima_repo"], "loftr", float(self.cfg["loftr_thr"]))
            mm.autocast_fp16(self.match)
            mm.minima_pairs(self.match, np.zeros((me.EDM_H, me.EDM_W), np.uint8), np.zeros((me.EDM_H, me.EDM_W), np.uint8), "loftr")
            self.speed = FS.install(self, speed, log)
            self._match_low, self._match_high = self.match, None
            if s250_high is not None:
                from nadirx.fused_match import install as fused
                os.environ["NADIR_MINIMA_CKPT"] = str(s250_high)
                mh = mm.load_matcher(self.cfg["minima_repo"], "loftr", float(self.cfg["loftr_thr"]))
                os.environ["NADIR_MINIMA_CKPT"] = str(s250)
                mm.autocast_fp16(mh)
                mm.minima_pairs(mh, np.zeros((me.EDM_H, me.EDM_W), np.uint8), np.zeros((me.EDM_H, me.EDM_W), np.uint8), "loftr")
                fused(mh.__self__.model.coarse_matching)
                self._match_high = FS.QueryCacheMinima(mh)
                log(f"fine high-alt matcher active (>= {os.environ.get('NADIR_ADAPTER_MAX_ALT', '?')} m)")
            self.last_candidate_s, self._alt, self.dem, self._dem_ctx, self._g, self._rg = 1.0, None, None, None, None, 1.0
            if dem_dir is not None:
                from nadir.dem_height import GroundHeight
                self.dem = GroundHeight(dem_dir)
                log(f"dem_height on: {len(self.dem.tiles)} DEM tile(s) from {dem_dir}")
            self.cands = []

        def _frame_prefix(self, rec):
            IE.Engine._frame_prefix(self, rec)
            if self._match_high is not None:
                _ma = os.environ.get("NADIR_ADAPTER_MAX_ALT")
                self.match = self._match_high if (_ma and float(rec["height_agl_m"]) >= float(_ma)) else self._match_low

        def retrieve(self, q1, rec):
            t = []
            for la, lo in self.cands:
                dla = 128.0 / 111320.0
                dlo = dla / np.cos(np.radians(la))
                t.append(dict(lat_min=la - dla, lat_max=la + dla, lon_min=lo - dlo, lon_max=lo + dlo))
            self.T = pd.DataFrame(t)
            self.tid = [f"c{i}" for i in range(len(t))]
            return np.arange(len(t)), np.zeros(len(t))

        def centres(self, rec, spots_latlon):
            n, e = IE.OB.optical_ne(rec, IE.OB.Convention(0.0, "abs_pitch", "ps"))
            return [tuple(float(v) for v in IE.offset_latlon(la, lo, e, n)) for la, lo in spots_latlon]

        _PF_STATE = ("_g", "_rg", "_rq")

        def prefetch(self, make_rec, spot_ll, level, stream=True):
            import time as _t
            self.prefetch_end()
            pf = dict(level=int(level), spot=tuple(float(v) for v in spot_ll), qtake=True, ctake=True, st=dict(level=int(level)),
                      setup=threading.Event(), crop_ready=threading.Event(), done=threading.Event())
            self._pf = pf
            side = None
            if pf["level"] >= 2 and stream:
                import torch
                if torch.cuda.is_available():
                    if getattr(self, "_pf_stream", None) is None:
                        self._pf_stream = torch.cuda.Stream()
                    side = self._pf_stream

            def body():
                import torch
                st, T0 = pf["st"], _t.perf_counter()
                try:
                    with torch.no_grad():
                        rec = pf["rec"] = make_rec()
                        self._frame_prefix(rec)
                        q = IE.Engine.query_images(self, rec)
                        pf.update(q=q, qstate={k: getattr(self, k) for k in self._PF_STATE if hasattr(self, k)})
                        self.cands = self.centres(rec, [pf["spot"]])
                        self.retrieve(None, rec)
                        g = self._g
                        footprint_m = float(max(q[1].shape)) * (g if g is not None else self.cfg["crop_gsd"])
                        pf["geom"] = tuple(self._crop_geometry(0, g, footprint_m))
                        st["setup_s"] = round(_t.perf_counter() - T0, 3)
                        pf["setup"].set()
                        t1 = _t.perf_counter()
                        pf["crop"] = IE.Engine._crop_at(self, *pf["geom"])
                        st["crop_s"] = round(_t.perf_counter() - t1, 3)
                        pf["crop_ready"].set()
                        if pf["level"] >= 2:
                            self._prefetch_match(pf, side)
                except Exception as exc:
                    st["err"] = f"{type(exc).__name__}: {exc}"[:200]
                finally:
                    st["thread_s"] = round(_t.perf_counter() - T0, 3)
                    pf["setup"].set()
                    pf["crop_ready"].set()
                    pf["done"].set()
            pf["thread"] = threading.Thread(target=body, name="early_fine", daemon=True)
            pf["thread"].start()

        def _prefetch_match(self, pf, side):
            import contextlib
            import time as _t
            import torch
            mm, me, cfg = self.mm, self.me, self.cfg
            gray, q_use = pf["crop"][0], pf["q"][1]
            with self._mlock:
                before = set(self.mcache)
                t0 = _t.perf_counter()
                try:
                    me.EDM_W, me.EDM_H = IE.fit_canvas(q_use.shape[0], q_use.shape[1])
                    with (torch.cuda.stream(side) if side is not None else contextlib.nullcontext()):
                        mm.match_candidate(self.match, "loftr", q_use, gray, cfg["early_exit"], "grid")
                    if side is not None:
                        side.synchronize()
                finally:
                    me.EDM_W, me.EDM_H = 640, 480
                self._pf_keys = set(self.mcache) - before
                pf["st"]["match_s"] = round(_t.perf_counter() - t0, 3)

        def prefetch_rec(self):
            pf = getattr(self, "_pf", None)
            if pf is None:
                return None
            pf["setup"].wait()
            return pf.get("rec")

        def prefetch_end(self):
            pf = getattr(self, "_pf", None)
            if pf is None:
                return None
            pf["done"].wait()
            self._pf, self._pf_keys = None, set()
            return dict(pf["st"])

        def query_images(self, rec):
            pf = getattr(self, "_pf", None)
            if pf is not None and pf.get("rec") is rec and pf.get("q") is not None and pf.pop("qtake", None) is not None:
                for k, v in pf["qstate"].items():
                    setattr(self, k, v)
                pf["st"]["query_hit"] = True
                return pf["q"]
            return IE.Engine.query_images(self, rec)

        def _crop_at(self, lat, lon, size, gsd):
            pf = getattr(self, "_pf", None)
            if pf is not None and pf.get("geom") == (lat, lon, size, gsd) and pf.pop("ctake", None) is not None:
                pf["done" if pf["level"] >= 2 else "crop_ready"].wait()
                if pf.get("crop") is not None:
                    pf["st"]["crop_hit"] = True
                    return pf["crop"]
            return IE.Engine._crop_at(self, lat, lon, size, gsd)

        def run(self, rec, spots_latlon, remaining, emit):
            self.last_candidate_s = 1.0
            self.last_crop_wait_s = self.last_crop_read_s = 0.0
            pf = getattr(self, "_pf", None)
            if pf is not None:
                import time as _t
                tw = _t.perf_counter()
                pf["setup"].wait()
                pf["st"]["spot_hit"] = bool(spots_latlon) and tuple(float(v) for v in spots_latlon[0]) == pf["spot"]
                if not pf["st"]["spot_hit"]:
                    pf["done"].wait()
                pf["st"]["wait_s"] = round(_t.perf_counter() - tw, 3)
            self.cands = self.centres(rec, spots_latlon)
            em = []

            def emit2(v):
                em.append(v)
                emit(v)
            out = self.infer(rec, remaining, emit2)
            if out.get("status") != "matched" and not out.get("revoke"):
                pr = [v for v in em if isinstance(v, dict) and v.get("status") == "matched"]
                if pr:
                    out = dict(pr[-1], kept_proposal=True, debug=out.get("debug"))
            return out

    cfg = {**FINE, "map_name": name, "minima_repo": str(minima_repo), **over}
    e = FineChain(str(ref), cfg)
    real = e.mm.match_candidate
    e.mcache, e.mkey, e.mstats = {}, "", dict(hits=0, misses=0)
    e._pf, e._pf_keys, e._mlock = None, set(), threading.RLock()

    def cached(match, method, q, gray, early, policy, **k):
        h = hashlib.md5()
        edm = (e.me.EDM_W, e.me.EDM_H)
        h.update(e.mkey.encode()); h.update(q.tobytes()); h.update(gray.tobytes()); h.update(f"{q.shape}{gray.shape}{early}{policy}{sorted(k)}{edm[0]}x{edm[1]}".encode())
        key = h.hexdigest()
        if key not in e.mcache:
            with e._mlock:
                if key not in e.mcache:
                    e.mstats["misses"] += 1
                    e.me.EDM_W, e.me.EDM_H = edm
                    v = real(match, method, q, gray, early, policy, **k)
                    e.mcache[key] = copy.deepcopy(v)
                    return v
        e.mstats["hits"] += 1
        if key in e._pf_keys:
            e._pf_keys.discard(key)
            if e._pf is not None:
                e._pf["st"]["match_hit"] = True
        return copy.deepcopy(e.mcache[key])

    def cache_frame(key):
        e._match_low.reset_query()
        if e._match_high is not None:
            e._match_high.reset_query()
        e.mcache.clear()
        e.mkey = key
        e.mstats.update(hits=0, misses=0)
    e.mm.match_candidate, e.cache_frame = cached, cache_frame
    return e
