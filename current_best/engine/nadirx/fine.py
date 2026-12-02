"""Fine matching: best-ship 7337356's chain (fine_bs/, vendored unchanged), fed coarse spots instead of its own retrieval.

Engine.__init__ loads best-ship's tile index, VLAD, MegaLoc, CFOG scorers and descriptors, which our coarse stage replaces
(fine-matching-update.md 4.2 item 4), so FineChain.__init__ keeps only what the chain uses: the settings, the map reader, the matcher.
Each spot becomes a per-frame candidate 'tile' of side 256 m centred on the spot after the nadir -> optical-axis shift (decision 2), the same
construction as T10's harness (worker_analyser/T10/fine_lib.py), so the crop rule `tile_footprint` gives 256 m + the footprint.
Dropped (decision 10): early coarse run, 9-version search, injection, the veto under 150 m, H4 (whole_frame), DEM.
"""
import json
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from nadirx import fine_speed as FS

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "fine_bs" / "scripts", ROOT / "fine_bs"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DROP = ("coarse_fallback", "extra_desc", "extra_desc_tiles", "vtok_grid", "vtok_mmap", "vtok_weight", "vtok_window", "desc_mmap", "whole_frame_above_m",
        "scorer_window")     # audit 19 Nov: dem_height no longer dropped (nadir/dem_height.py now exists; default off)


def utm_lon0(path):
    """Central meridian of the map's UTM zone, for best-ship's UTM helpers (NADIR_UTM_LON0). Refuses a map that is not UTM (the UTM guard)."""
    import rasterio
    with rasterio.open(path) as s:
        e = s.crs.to_epsg()
    if not e or not (32601 <= e <= 32660 or 32701 <= e <= 32760):
        raise SystemExit(f"map CRS EPSG:{e} is not a UTM zone: fine matching would place answers wrongly")
    return (e % 100) * 6 - 183


def mvp_config():
    c = json.load(open(ROOT / "fine_bs" / "container" / "config" / "mvp.json"))
    for k in DROP:
        c.pop(k, None)
    c.update(fallback_ranks=[6, 30], retrieval_depth=30)
    return c


def _roma(repo, mm):
    """MINIMA-RoMa (large) behind the matcher interface the fine chain uses: (qc, tc) uint8 gray canvases -> dict(mkpts0, mkpts1, mconf) in canvas pixels."""
    import sys as _s
    from types import SimpleNamespace
    repo = os.environ.get("NADIR_ROMA_REPO", repo)     # the MINIMA copy that holds weights/minima_roma.pth
    cwd = os.getcwd(); os.chdir(repo); _s.path.insert(0, repo)
    try:
        import load_model as LM
        w = LM.load_roma(SimpleNamespace(ckpt=repo + "/weights/minima_roma.pth", ckpt2="large"))
    finally:
        os.chdir(cwd)

    def match(qc, tc):
        d = w.from_cv_imgs(np.repeat(qc[..., None], 3, -1), np.repeat(tc[..., None], 3, -1))
        k0, k1 = np.asarray(d["mkpts0"], np.float64), np.asarray(d["mkpts1"], np.float64)
        return dict(mkpts0=k0, mkpts1=k1, mconf=np.asarray(d.get("mconf", np.ones(len(k0))), np.float32))
    print("MATCHER roma", repo + "/weights/minima_roma.pth", flush=True)
    return match


def make(ref, s250, minima_repo, over=None, speed=None, log=print):
    """ref: a folder with reference_map/<map_name>/ref.tif (+ ref.tif.json naming the raw map for crops finer than 0.5 m)."""
    name = (over or {}).get("map_name")
    if name is None:
        name = sorted(os.listdir(Path(ref) / "reference_map"))[0]
    tif = Path(ref) / "reference_map" / name / "ref.tif"
    os.environ["NADIR_UTM_LON0"] = str(utm_lon0(tif))
    import rasterio
    with rasterio.open(tif) as s:
        os.environ["NADIR_UTM_SOUTH"] = "1" if 32701 <= s.crs.to_epsg() <= 32760 else "0"     # read by nadir.thermal at import: one map per process
    if s250:
        os.environ["NADIR_MINIMA_CKPT"] = str(s250)
    else:                       # job A arm stock_fine: match_minima.py loads the repo's own weights/minima_loftr.ckpt
        os.environ.pop("NADIR_MINIMA_CKPT", None)
    os.environ.setdefault("MINIMA_REPO", str(minima_repo))
    from nadir import ir_engine as IE

    class FineChain(IE.Engine):
        def __init__(self, reference, config=None):
            import match_edm as me
            import match_minima as mm
            from build_queries_visloc import preprocess
            D = IE.D
            self.cfg = {k.lower(): v for k, v in vars(D).items() if k.isupper()}
            self.cfg.update(config or {})
            self.me, self.mm, self.preprocess, self.wrrf = me, mm, preprocess, None
            self.whole_map = True
            self.T, self.tid, self.tdesc, self.extra, self.coarse, self.scorers = pd.DataFrame(), [], [], [], None, {}
            self.map = IE.thermal.ThermalMap(str(reference), self.cfg.get("map_name", "changsha"))
            self._fine_source(reference)
            if not self.cfg.get("fine_map_src"):      # T10's fix: no raw source (d1 tests) -> keep the low-altitude rule on the working copy
                self.cfg["low_alt_m"], self.cfg["low_gsd_fine"] = float(mvp_config().get("low_alt_m", 0.0)), True
            self.tmp = tempfile.mkdtemp(prefix="nadirx_fine_")
            self._ref, self._tl = str(reference), threading.local()
            self.pool = ThreadPoolExecutor(max_workers=3)
            if os.environ.get("NADIR_FINE_METHOD") == "roma":     # hif_fine_v1 benchmark copy: MINIMA-RoMa as the fine matcher (research comparison only)
                self.match = _roma(self.cfg.get("minima_repo") or os.environ.get("MINIMA_REPO"), mm)
            else:
                self.match = mm.load_matcher(self.cfg.get("minima_repo") or os.environ.get("MINIMA_REPO"), "loftr", float(self.cfg.get("loftr_thr", 0.2)))  # loftr_thr: hif_fine_v1 benchmark copy
            if os.environ.get("NADIR_FINE_METHOD") == "roma":
                pass
            elif self.cfg["match_batch"] > 1 or self.cfg["cudnn_benchmark"] or self.cfg["compile"] or self.cfg.get("trt_backbone"):
                self.match = mm.FastMinima(self.match, self.cfg["fp16"], self.cfg["match_batch"], self.cfg["cudnn_benchmark"], self.cfg["compile"], self.cfg.get("trt_backbone"))
            elif self.cfg["fp16"]:
                mm.autocast_fp16(self.match)
            mm.minima_pairs(self.match, np.zeros((me.EDM_H, me.EDM_W), np.uint8), np.zeros((me.EDM_H, me.EDM_W), np.uint8), "loftr")
            self.speed = FS.install(self, speed, log) if (speed is not None and os.environ.get("NADIR_FINE_METHOD") != "roma") else []    # nadirx/fine_speed.py (pipeline settings fine_*); None = as vendored
            self.startup_s, self.last_candidate_s, self._alt, self.dem, self._dem_ctx, self._g, self._rg = 0.0, 1.0, None, None, None, None, 1.0
            if self.cfg.get("dem_height"):   # audit 19 Nov: this class bypasses Engine.__init__, so the DEM (per-candidate crop scale + matched-ground-point tilt step) was never built
                from nadir.dem_height import GroundHeight
                self.dem = GroundHeight(self.cfg.get("dem_dir") or (Path(str(reference)) / "dem"))
                log(f"dem_height on: {len(self.dem.tiles)} DEM tile(s) from {self.cfg.get('dem_dir')}")
            self.cands = []

        def retrieve(self, q1, rec):
            t = []
            for la, lo in self.cands:
                dla = 128.0 / 111320.0
                dlo = dla / np.cos(np.radians(la))
                t.append(dict(lat_min=la - dla, lat_max=la + dla, lon_min=lo - dlo, lon_max=lo + dlo))
            self.T = pd.DataFrame(t)
            self.tid = [f"c{i}" for i in range(len(t))]
            if hasattr(self, "_ixa"):
                del self._ixa
            return np.arange(len(t)), np.zeros(len(t))

        def centres(self, rec, spots_latlon):
            """Spot = estimated nadir point -> crop centre = spot + the optical-axis offset, from this record's metadata."""
            conv = IE.OB.Convention(self.cfg.get("oblique_yaw_offset", 0.0), self.cfg.get("oblique_depression", "abs_pitch"), self.cfg.get("oblique_convention", "gimbal"))
            n, e = IE.OB.optical_ne(rec, conv)
            return [tuple(float(v) for v in IE.offset_latlon(la, lo, e, n)) for la, lo in spots_latlon]

        def shadow(self, res, tile, shape, rec, qshape):
            """Logging only (log_shadow): best-ship's shadow (the UAV position this candidate gives, its inlier spread), plus, with the
            abstain_hook setting, the abstention layer's signals (abstain.cand_feats): elongation, worst-case residual, MAGSAC support, the
            jackknife spread of the position (m) and every window with 8+ inliers as [index, inliers, lat, lon]. Every extra position
            goes through best-ship's own result(), so all are UAV positions. Never changes an answer; a failure is logged, not raised."""
            import time as _time
            _th0 = _time.perf_counter()     # 2 Dec timing: from here, so t_hook includes best-ship's shadow position (log_shadow) as well
            defer = bool(self.cfg.get("abstain_hook") and self.cfg.get("abstain_hook_defer"))
            if defer:
                # 2 Dec deferred positions: best-ship's shadow() runs the full position solve (result(): tilt fit, DEM, PnP) for EVERY
                # candidate, ~4 s a frame on a 3050. Keep what it needs and solve later (position_of), only for the candidates the rules
                # read (pipeline.py _fill_positions). The inlier hull is cheap and the rescue reads it, so it is computed now.
                if res.get("H") is None:
                    return {}
                d = dict(_sid=len(self._sctx))
                self._sctx.append((res, tile, shape, rec, qshape))
                q = np.asarray(res.get("inlier_pts", []), float)
                if len(q) >= 3:
                    import cv2 as _cv2
                    d["hull"] = round(float(_cv2.contourArea(_cv2.convexHull(q[:, :2].astype(np.float32))) / (qshape[0] * qshape[1])), 4)
            else:
                d = super().shadow(res, tile, shape, rec, qshape)
            # best-ship builds the candidate as dict(..., **_match_feats, **shadow): both return "spread", which would raise TypeError.
            # _match_feats' spread (hull area / query area) is the one the layer uses; shadow keeps its own as "hull"-only.
            d.pop("spread", None)
            if not self.cfg.get("abstain_hook") or ("lat" not in d and "_sid" not in d):
                self.t_hook = getattr(self, "t_hook", 0.0) + (_time.perf_counter() - _th0)
                return d
            from abstain import cand_feats as CFT
            try:
                def pos(H, inl):
                    o = self.result(dict(inl=inl, res=dict(res, H=np.asarray(H, np.float64).tolist()), tile=tile, shape=shape, rank=0, stage="shadow",
                                         policy="grid"), rec, qshape, {}, final=False)
                    return [round(float(o["latitude"]), 7), round(float(o["longitude"]), 7)]
                pts = res.get("inlier_pts") if res.get("inlier_pts") is not None else []
                d.update(elong=CFT.elongation(pts), res_p90=CFT.res_p90(res["H"], pts))
                if res.get("mk") is not None:
                    d["magsac"] = CFT.magsac_support(res["H"], *res["mk"])
                if self.cfg.get("abstain_hook_lazy") or defer:     # 2 Dec lazy hook: keep what the jackknife needs; jack_at() computes it later, only for ivw4's members
                    self._jctx[d["_sid"] if defer else (round(float(d["lat"]), 7), round(float(d["lon"]), 7))] = (res, tile, shape, rec, qshape, pts)
                elif not self.cfg.get("abstain_hook_lite"):     # 2 Dec lite hook: the rescue (corro_safe) reads neither; only switch / ivw4 / logging do
                    self._tl.no_tilt = True       # the extra positions only feed spreads: skip the image-tilt fit (5x the fine time on the final arm)
                    try:
                        d["jack_m"] = CFT.spread_m([pos(H, res["inliers"]) for H in CFT.half_fits(pts)])
                        d["wins"] = [[int(w[0]), int(w[1]), *pos(w[2], w[1])] for w in (res.get("wins") or []) if w[2] is not None and w[1] >= 8]
                    finally:
                        self._tl.no_tilt = False
            except Exception as exc:
                d["hook_err"] = f"{type(exc).__name__}: {exc}"[:120]
            self.t_hook = getattr(self, "t_hook", 0.0) + (_time.perf_counter() - _th0)     # 2 Dec timing: abstain-hook seconds this frame
            return d

        def position_of(self, sid):
            """2 Dec deferred positions: (lat, lon) of the candidate shadow() kept as _sid, solved now by best-ship's own result() exactly as
            its shadow() would have; cached; None if the solve fails. Counted in t_hook."""
            if sid in self._spos:
                return self._spos[sid]
            import time as _time
            t0 = _time.perf_counter()
            res, tile, shape, rec, qshape = self._sctx[sid]
            try:
                o = self.result(dict(inl=res["inliers"], res=res, tile=tile, shape=shape, rank=0, stage="shadow", policy="grid"), rec, qshape, {}, final=False)
                ll = (round(o["latitude"], 7), round(o["longitude"], 7))
            except Exception:
                ll = None
            self._spos[sid] = ll
            self.t_hook = getattr(self, "t_hook", 0.0) + (_time.perf_counter() - t0)
            return ll

        def jack_at(self, key, lon=None):
            """2 Dec lazy hook: the jackknife spread (m) of a candidate, computed now from what shadow() kept; key = its _sid (deferred
            positions) or its (lat, lon) (lat, lon given as two arguments); None if it was not kept or the fit fails. Counted in t_hook."""
            k = key if lon is None else (round(float(key), 7), round(float(lon), 7))
            ctx = getattr(self, "_jctx", {}).get(k)
            if ctx is None:
                return None
            from abstain import cand_feats as CFT
            import time as _time
            res, tile, shape, rec, qshape, pts = ctx
            t0 = _time.perf_counter()

            def pos(H, inl):
                o = self.result(dict(inl=inl, res=dict(res, H=np.asarray(H, np.float64).tolist()), tile=tile, shape=shape, rank=0, stage="shadow",
                                     policy="grid"), rec, qshape, {}, final=False)
                return [round(float(o["latitude"]), 7), round(float(o["longitude"]), 7)]
            self._tl.no_tilt = True
            try:
                return CFT.spread_m([pos(H, res["inliers"]) for H in CFT.half_fits(pts)])
            except Exception:
                return None
            finally:
                self._tl.no_tilt = False
                self.t_hook = getattr(self, "t_hook", 0.0) + (_time.perf_counter() - t0)

        def run(self, rec, spots_latlon, remaining, emit):
            """The whole chain on these spots. -> best-ship's result dict, with the last matched proposal kept unless revoked (as best-ship's runner)."""
            self.t_hook = 0.0                      # 2 Dec timing: abstain-hook seconds in this frame (read by pipeline.py)
            self._jctx = {}                        # 2 Dec lazy hook: this frame's jackknife inputs, by candidate position (never carried to the next frame)
            self._sctx, self._spos = [], {}        # 2 Dec deferred positions: this frame's unsolved candidates and the solved ones (per frame only)
            self._lcs0 = self.last_candidate_s     # Stage 1 exhaustive log: the deadline state this frame started with (it carries over between frames)
            if not os.environ.get("NADIR_LCS_CARRY"):   # end-term rule: no state from one image to the next. The candidate-time estimate starts at its
                # start-up value every frame (3 Dec: the default; was opt-in via NADIR_LCS_PER_FRAME, so a config without it carried the previous
                # frame's timing). NADIR_LCS_CARRY=1 restores the old carry-over, for replaying pre-1 Dec research logs only.
                self.last_candidate_s = self._lcs0 = 1.0
                self.last_crop_wait_s = self.last_crop_read_s = 0.0   # crop-aware budget: no carry-over between images either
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

        def exhaustive(self, rec, spots_latlon, coarse_dec, fd):
            """Stage 1 (hif_fine_v1 research; pipeline cfg exhaustive, default off). Logging only, run AFTER the frame's answer and its clock
            (pipeline.py, after t_total), so it cannot change an answer. Every candidate the chain could match, with ALL windows (no early exit,
            no deadline): grid at the matching gsd (every rank), grid at each gsd_retry gsd (top-k), the centre window (centre_ranks), the two-pass
            crop of the 2 strongest valid top-k candidates, and the verify z of each candidate's strongest window (and of its early-exit window
            when that differs). Per window: [index, inliers, valid (homography_ok and gate_ok, as the chain tests it), lat, lon, seconds, H (>= 10
            inliers)]. ft_code/replay.py re-applies the chain's rules to this. The state that carries over between frames is restored."""
            import time as _t
            import cv2
            mm, cfg = self.mm, self.cfg
            lcs, lw = self.last_candidate_s, mm.LOG_WINDOWS
            T0 = _t.perf_counter()
            keys = ("accept_thr", "fallback_accept_thr", "centre_accept_thr", "early_exit", "topk", "fallback_ranks", "centre_ranks", "centre_fallback",
                    "two_pass", "two_pass_min", "two_pass_margin", "gsd_retry", "verify_accept", "revoke_weak", "rot_override", "geom_gate", "deep_accept",
                    "weak_defer", "ambiguity_rho", "early_stop_inl", "stage_order", "second_looks", "dense_windows", "verify_mid", "verify_reserve_s", "cand_wall_budget")
            out = dict(v=1, lcs0=getattr(self, "_lcs0", None), stages=fd.get("stages"), total_s=fd.get("total_s"),
                       coarse_dec={k: coarse_dec.get(k) for k in ("status", "lat", "lon", "why")}, cfg={k: cfg.get(k) for k in keys},
                       lowalt=os.environ.get("NADIR_LOWALT_THR"), g={}, runs=[], two_pass=[])
            mm.LOG_WINDOWS = True
            mm.LOG_POOL = bool(cfg.get("exhaustive_pool", True))
            mm.FILL_STATS[0] = mm.FILL_STATS[1] = 0
            try:
                self.cands = self.centres(rec, spots_latlon)
                top, _ = self.retrieve(None, rec)
                self._alt = rec["height_agl_m"]
                n = len(top)
                out["cands"] = [[round(a, 7), round(b, 7)] for a, b in self.cands]
                E = int(cfg["early_exit"] or 0)

                def windows(q, gray, ti, tile, policy, gate_inl=True, off=None, full_shape=None, fit=True):
                    t0 = _t.perf_counter()
                    me_ = self.me
                    if cfg.get("primary_look"):     # hif_fine_v1 audit 4c (default off): the photometric look of EVERY match, as the engine's candidate() applies it
                        gray, q = IE.apply_look(gray, q, cfg["primary_look"])
                    if fit and cfg.get("match_canvas") == "fit":     # as candidate(): the canvas holds the whole query (two-pass keeps 640 x 480, as second_pass)
                        me_.EDM_W, me_.EDM_H = IE.fit_canvas(q.shape[0], q.shape[1])
                    try:
                        res, _nw = mm.match_candidate(self.match, "loftr", q, gray, 0, policy)
                    finally:
                        me_.EDM_W, me_.EDM_H = 640, 480
                    qh, qw = q.shape[:2]
                    gs = full_shape or gray.shape
                    W, Hs, prev = [], {}, t0
                    for w in res.get("wins") or []:
                        wi, inl, H = int(w[0]), int(w[1]), w[2]
                        tw = w[3] if len(w) > 3 else None
                        row = [wi, inl, 0, None, None, None if tw is None else round(tw - prev, 4)]
                        prev = tw if tw is not None else prev
                        if H is not None:
                            Hf = np.asarray(H, np.float64)
                            if off is not None:
                                Hf = np.array([[1, 0, off[0]], [0, 1, off[1]], [0, 0, 1.0]]) @ Hf
                            Hs[wi] = Hf
                            ok = IE.homography_ok(Hf, qw, qh, gs[1], gs[0]) and self.gate_ok(Hf, qw, qh, inl if gate_inl else None, alt=self._tile_alt(ti))
                            row[2] = int(bool(ok))
                            if inl >= 8:
                                try:
                                    o = self.result(dict(inl=inl, res=dict(H=Hf.tolist(), inliers=inl), tile=tile, shape=gs, rank=0, stage="exh", policy=policy), rec, (qh, qw), {}, final=False)
                                    row[3], row[4] = round(float(o["latitude"]), 7), round(float(o["longitude"]), 7)
                                except Exception:
                                    pass
                            if inl >= 10:
                                row.append([round(float(x), 7) for x in (Hf / Hf[2, 2]).ravel()])
                        W.append(row)
                    pf = res.get("pool_fit")
                    self._exh_pool = None
                    if pf is not None:     # the pooled RANSAC over all windows: [inliers, valid, lat, lon, H]
                        pi_, pH = pf
                        prow = [int(pi_), 0, None, None]
                        if pH is not None:
                            Hf = np.asarray(pH, np.float64)
                            if off is not None:
                                Hf = np.array([[1, 0, off[0]], [0, 1, off[1]], [0, 0, 1.0]]) @ Hf
                            prow[1] = int(bool(IE.homography_ok(Hf, qw, qh, gs[1], gs[0]) and self.gate_ok(Hf, qw, qh, pi_ if gate_inl else None, alt=self._tile_alt(ti))))
                            if pi_ >= 8:
                                try:
                                    o = self.result(dict(inl=pi_, res=dict(H=Hf.tolist(), inliers=pi_), tile=tile, shape=gs, rank=0, stage="exh", policy=policy), rec, (qh, qw), {}, final=False)
                                    prow[2], prow[3] = round(float(o["latitude"]), 7), round(float(o["longitude"]), 7)
                                except Exception:
                                    pass
                            prow.append([round(float(x), 7) for x in (Hf / Hf[2, 2]).ravel()])
                        self._exh_pool = prow
                    return W, round(_t.perf_counter() - t0, 3), Hs

                def chosen(W, e):
                    """The window match_candidate returns with early exit e: the first strictly better window, stop once it has >= e inliers."""
                    b = None
                    for row in W:
                        if b is None or row[1] > b[1]:
                            b = row
                        if e and b[1] >= e:
                            break
                    return b

                prim = None
                gm_list = [float(x) for x in (cfg.get("gsd_retry") or [])] + [1.0]     # the matching gsd last: the engine state (_rq, _g) ends on it
                for mult in gm_list:
                    cfg["_g_mult"] = mult
                    try:
                        q1, q05 = self.query_images(rec)
                    finally:
                        cfg["_g_mult"] = 1.0
                    gm = self._g if self._g is not None else cfg["crop_gsd"]
                    out["g"][str(mult)] = [round(float(gm), 4), list(q05.shape)]
                    crops, Hall = {}, {}
                    for r in (range(1, n + 1) if mult == 1.0 else range(1, min(cfg["topk"], n) + 1)):
                        ti = int(top[r - 1])
                        tc = _t.perf_counter()
                        gray, tile = self.crop(ti, self._g, float(max(q05.shape)) * gm)
                        tc = round(_t.perf_counter() - tc, 3)     # crop read time (one thread; the chain reads crops on 3 background threads)
                        crops[ti] = (gray, tile)
                        W, s, Hs = windows(q05, gray, ti, tile, "grid")
                        Hall[("grid", r)] = Hs
                        out["runs"].append(dict(gsd=mult, policy="grid", rank=r, tshape=list(gray.shape), s=s, crop_s=tc, wins=W, pool=self._exh_pool))
                    if mult == 1.0:
                        prim = (q05, crops, Hall)
                    else:
                        reg, reg_qc = Hall, (q05, crops)     # verify z of retry runs uses the retry query and crops (as the engine's fixed verify_accept)
                q05, crops, Hall = prim
                if cfg.get("centre_fallback"):
                    lo, hi = cfg["centre_ranks"]
                    for r in range(lo, min(hi, n) + 1):
                        ti = int(top[r - 1])
                        gray, tile = crops[ti]
                        W, s, Hs = windows(q05, gray, ti, tile, "center_only")
                        Hall[("centre", r)] = Hs
                        out["runs"].append(dict(gsd=1.0, policy="center_only", rank=r, tshape=list(gray.shape), s=s, wins=W, pool=self._exh_pool))
                # two-pass: the 2 strongest valid top-k candidates (>= two_pass_min) by their early-exit window
                if cfg.get("two_pass"):
                    cand = []
                    for R_ in out["runs"]:
                        if R_["gsd"] == 1.0 and R_["policy"] == "grid" and R_["rank"] <= cfg["topk"]:
                            b = chosen(R_["wins"], E)
                            if b is not None and b[2] and b[1] >= cfg["two_pass_min"]:
                                cand.append((-b[1], R_["rank"], b[0]))
                    h, w = q05.shape[:2]
                    for _neg, r, wi in sorted(cand)[:2]:
                        ti = int(top[r - 1])
                        gray, tile = crops[ti]
                        H = Hall[("grid", r)][wi]
                        c = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(-1, 2)
                        cx, cy = c.mean(0)
                        half_w, half_h = (max(cfg["two_pass_margin"] * (c[:, 0].max() - c[:, 0].min()), w) / 2, max(cfg["two_pass_margin"] * (c[:, 1].max() - c[:, 1].min()), h) / 2)
                        x0, y0 = int(max(0, round(cx - half_w))), int(max(0, round(cy - half_h)))
                        x1, y1 = int(min(gray.shape[1], round(cx + half_w))), int(min(gray.shape[0], round(cy + half_h)))
                        d = dict(rank=r, first=-_neg, win=wi, box=[x0, y0, x1, y1])
                        if x1 - x0 < w // 2 or y1 - y0 < h // 2:
                            d["skipped"] = True
                        else:
                            d["wins"], d["s"], _ = windows(q05, gray[y0:y1, x0:x1], ti, tile, "grid", gate_inl=False, off=(x0, y0), full_shape=gray.shape, fit=False)
                            d["pool"] = self._exh_pool
                        out["two_pass"].append(d)
                # verify z (CPU): each candidate's strongest window and its early-exit window, >= 12 inliers, on the matching-gsd query and crop
                if cfg.get("verify_accept"):
                    jobs = []
                    for R_ in out["runs"]:
                        key = ("grid" if R_["policy"] == "grid" else "centre", R_["rank"])
                        Hs = (reg if R_["gsd"] != 1.0 else Hall).get(key, {})
                        ws = sorted({x[0] for x in (chosen(R_["wins"], 0), chosen(R_["wins"], E)) if x is not None and x[1] >= 12 and x[0] in Hs})
                        R_["z"] = {}
                        for wi in ws:
                            ti_ = int(top[R_["rank"] - 1]); qv, cv = reg_qc if R_["gsd"] != 1.0 else (q05, crops)
                            jobs.append((R_, wi, ti_, Hs[wi], qv, cv[ti_][0]))
                    t0 = _t.perf_counter()
                    with ThreadPoolExecutor(int(cfg.get("verify_threads") or 3)) as ex:
                        zs = list(ex.map(lambda j: IE.verify_z(j[4], j[5], j[3]), jobs))
                    for j, z in zip(jobs, zs):
                        j[0]["z"][str(j[1])] = None if not np.isfinite(z) else round(float(z), 3)
                    out["z_s"] = round(_t.perf_counter() - t0, 3)
            finally:
                mm.LOG_WINDOWS = lw
                mm.LOG_POOL = False
                self.last_candidate_s = lcs
                cfg["_g_mult"] = 1.0
                self.mcache.clear()
            out["fill"] = list(mm.FILL_STATS)     # [matches, matches on the rotation fill] over every window of this frame's exhaustive pass
            out["s"] = round(_t.perf_counter() - T0, 2)
            return out

    cfg = {**mvp_config(), "map_name": name, "minima_repo": str(minima_repo), **(over or {})}
    if cfg.get("fill_mask"):     # hif_fine_v1 Stage 3 (default off): drop matches on the query's rotation fill before RANSAC
        import match_minima as _mmf
        _mmf.FILL_MASK = True
    if cfg.get("map_side") == "whole":     # hif_fine_v1 W1 (default off): the whole crop in one LoFTR call per candidate (grid policy only; centre stays one window)
        import match_minima as _mmw
        _mmw.WHOLE_MAP = True
    if cfg.get("abstain_hook"):     # logging only (abstention layer): per-candidate positions, match signals and window results
        import match_minima
        match_minima.LOG_WINDOWS = True
        cfg.update(log_shadow=True, log_match_feats=True)
    e = FineChain(str(ref), cfg)
    # match cache (T10's method): a match is reused when the query, the crop, the early-exit and the policy are the same bytes, so a shadow
    # arm's chain costs only its new crops. The key starts with the frame; `cache_frame` clears it per frame.
    import copy
    import hashlib
    real = e.mm.match_candidate
    e.mcache, e.mkey, e.mstats = {}, "", dict(hits=0, misses=0)

    def cached(match, method, q, gray, early, policy, **k):
        h = hashlib.md5()
        h.update(e.mkey.encode()); h.update(q.tobytes()); h.update(gray.tobytes()); h.update(f"{q.shape}{gray.shape}{early}{policy}{sorted(k)}{e.me.EDM_W}x{e.me.EDM_H}".encode())     # + the matching canvas (hif_fine_v1: match_canvas fit and 640 x 480 calls on the same bytes are different matches)
        key = h.hexdigest()
        if key in e.mcache:
            e.mstats["hits"] += 1
            return copy.deepcopy(e.mcache[key])      # a copy: the chain may add fields to the result it gets
        e.mstats["misses"] += 1
        v = real(match, method, q, gray, early, policy, **k)
        e.mcache[key] = copy.deepcopy(v)
        return v

    def cache_frame(key):
        if isinstance(e.match, FS.QueryCacheMinima):
            e.match.reset_query()
        e.mcache.clear()
        e.mkey = key
        e.mstats.update(hits=0, misses=0)
    e.mm.match_candidate, e.cache_frame = cached, cache_frame
    return e
