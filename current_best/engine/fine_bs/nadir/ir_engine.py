import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nadir import oblique as OB
from nadir import thermal, uav_position
from nadir.geo import homography_ok, offset_latlon

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def read_native(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint16:
        return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img.ndim == 3:
        img = img[..., 0]
    lo, hi = np.percentile(img, (1, 99))
    return np.clip((img.astype(np.float32) - lo) / max(float(hi - lo), 1.0) * 255.0, 0, 255).astype(np.uint8)


def homography_similarity(H, w, h):
    H = np.asarray(H, np.float64)
    x, y = w / 2.0, h / 2.0
    d = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    J = np.array([[(H[0, 0] * d - (H[0, 0] * x + H[0, 1] * y + H[0, 2]) * H[2, 0]) / d ** 2, (H[0, 1] * d - (H[0, 0] * x + H[0, 1] * y + H[0, 2]) * H[2, 1]) / d ** 2],
                  [(H[1, 0] * d - (H[1, 0] * x + H[1, 1] * y + H[1, 2]) * H[2, 0]) / d ** 2, (H[1, 1] * d - (H[1, 0] * x + H[1, 1] * y + H[1, 2]) * H[2, 1]) / d ** 2]])
    return float(np.sqrt(abs(np.linalg.det(J)))), float(np.degrees(np.arctan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1])))


def rotation_ok(H, w, h, max_rot):
    return abs(homography_similarity(H, w, h)[1]) <= max_rot


def matching_gsd(cfg, height_agl_m, f_px):
    div, floor = cfg["adaptive_match_div"], cfg["crop_gsd"]
    native = height_agl_m / f_px
    if height_agl_m < cfg["low_alt_m"] or (cfg["low_gsd_fine"] and native / div < cfg["crop_gsd"]):
        div, floor = cfg["low_alt_div"], cfg["low_alt_floor"]
    return float(np.clip(native / div, floor, 8.0))


def fit_canvas(qh, qw, base=(640, 480), mult=32):
    up = lambda v: -(-int(v) // mult) * mult
    return max(base[0], up(qw)), max(base[1], up(qh))


RING = [(int(round(r * np.cos(a))), int(round(r * np.sin(a)))) for r in (16, 24, 32) for a in np.arange(8) * np.pi / 4]


def verify_z(q, gray, H):
    import cfog_rank as cr
    Hh, Ww = gray.shape
    qw = cv2.warpPerspective(q, H, (Ww, Hh), flags=cv2.INTER_LINEAR)
    m0 = (cv2.warpPerspective((q > 0).astype(np.uint8), H, (Ww, Hh), flags=cv2.INTER_NEAREST) > 0) & (gray > 0)
    ys, xs = np.nonzero(m0)
    if len(ys) < 500:
        return float("nan")
    y0, y1, x0, x1 = max(0, ys.min() - 40), min(Hh, ys.max() + 41), max(0, xs.min() - 40), min(Ww, xs.max() + 41)
    Fq, Fc = cr.cfog(qw[y0:y1, x0:x1], 9, 1.0), cr.cfog(gray[y0:y1, x0:x1], 9, 1.0)
    M = cv2.erode(m0[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def at(dx, dy):
        Fs, Ms = np.roll(np.roll(Fq, dy, 1), dx, 2), np.roll(np.roll(M, dy, 0), dx, 1)
        if dy > 0: Ms[:dy] = False
        elif dy < 0: Ms[dy:] = False
        if dx > 0: Ms[:, :dx] = False
        elif dx < 0: Ms[:, dx:] = False
        if Ms.sum() < 200:
            return float("nan")
        v = []
        for a, b in zip(Fs, Fc):
            a, b = a[Ms], b[Ms]; a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
            v.append((a * b).sum() / d if d > 0 else 0.0)
        return float(np.mean(v))
    s0 = at(0, 0); ring = np.array([at(dx, dy) for dx, dy in RING]); ring = ring[np.isfinite(ring)]
    if len(ring) < 4 or not np.isfinite(s0) or ring.std() <= 0:
        return float("nan")
    return float((s0 - ring.mean()) / ring.std())


def _tilt_desc(img):
    g = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    d = np.stack([cv2.GaussianBlur(np.abs(gx * math.cos(k * math.pi / 4) + gy * math.sin(k * math.pi / 4)), (0, 0), 1.5) for k in range(4)], -1)
    return (d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-3)).astype(np.float32)


def _refine_matches(qd, md, q, m, T=10, S=6):
    out = np.full((len(q), 2), np.nan); qual = np.zeros(len(q))
    for i, ((qx, qy), (mx, my)) in enumerate(zip(q, m)):
        qx, qy, mx, my = int(round(qx)), int(round(qy)), int(round(mx)), int(round(my))
        if qy - T < 0 or qx - T < 0 or qy + T + 1 > qd.shape[0] or qx + T + 1 > qd.shape[1]:
            continue
        if my - T - S < 0 or mx - T - S < 0 or my + T + S + 1 > md.shape[0] or mx + T + S + 1 > md.shape[1]:
            continue
        tp = qd[qy - T:qy + T + 1, qx - T:qx + T + 1]
        if tp.std() < 1e-4:
            continue
        c = cv2.matchTemplate(md[my - T - S:my + T + S + 1, mx - T - S:mx + T + S + 1], tp, cv2.TM_SQDIFF)
        y0, x0 = np.unravel_index(np.argmin(c), c.shape)
        if 0 < y0 < c.shape[0] - 1 and 0 < x0 < c.shape[1] - 1:
            dx = 0.5 * (c[y0, x0 - 1] - c[y0, x0 + 1]) / (c[y0, x0 - 1] - 2 * c[y0, x0] + c[y0, x0 + 1] + 1e-9)
            dy = 0.5 * (c[y0 - 1, x0] - c[y0 + 1, x0]) / (c[y0 - 1, x0] - 2 * c[y0, x0] + c[y0 + 1, x0] + 1e-9)
            out[i] = (mx + (x0 - S) + np.clip(dx, -0.5, 0.5), my + (y0 - S) + np.clip(dy, -0.5, 0.5))
            qual[i] = float(np.median(c) / (c[y0, x0] + 1e-6))
    _refine_matches.quality = qual
    return out


def takeoff_elev_usable(te, check_m=None):
    try:
        v = float(te)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(v)) and (v != 0.0 or bool(check_m))


class Engine:
    _hnote = {}

    def gate_ok(self, H, w, h, inliers=None):
        gate = self.cfg["geom_gate"]
        ro = self.cfg["rot_override"]
        max_rot = gate[1]
        if inliers is not None and inliers >= ro[0]:
            max_rot = max(gate[1], ro[1])
        return rotation_ok(H, w, h, max_rot)

    def _fine_source(self, ref):
        if self.cfg.get("fine_map_src") == "auto":
            self.cfg["fine_map_src"] = None
            side = Path(ref) / "reference_map" / self.cfg["map_name"] / "ref.tif.json"
            if side.exists():
                j = json.loads(side.read_text())
                if not Path(j["src"]).exists() and j.get("src_rel") and (side.parent / j["src_rel"]).exists():
                    j["src"] = str((side.parent / j["src_rel"]).resolve())
                if not Path(j["src"]).exists():
                    raise RuntimeError(f"fine map source missing: {j['src']} (named in {side}). Restore it or repoint the sidecar.")
                if j.get("render"):
                    self.cfg["fine_map_src"], self.cfg["fine_map_limits"] = j["src"], [j["lo"], j["hi"]]
                    self.cfg["fine_map_bands"], self.cfg["fine_map_render"] = j["bands"], j["render"]
                elif j.get("per_band"):
                    self.cfg["fine_map_src"], self.cfg["fine_map_limits"] = j["src"], [[l[0] for l in j["limits"]], [l[1] for l in j["limits"]]]
                    self.cfg["fine_map_bands"] = j["bands"]
                else:
                    self.cfg["fine_map_src"], self.cfg["fine_map_limits"] = j["src"], [j["lo"], j["hi"]]
        if not self.cfg.get("fine_map_src"):
            self.cfg["low_alt_m"], self.cfg["low_gsd_fine"] = 0.0, False

    def _map(self, fine=False):
        if fine:
            if not hasattr(self._tl, "fmap"):
                self._tl.fmap = thermal.StretchedSatMap(self.cfg["fine_map_src"], *self.cfg["fine_map_limits"], bands=self.cfg.get("fine_map_bands"), render=self.cfg.get("fine_map_render"))
            return self._tl.fmap
        if threading.current_thread() is threading.main_thread():
            return self.map
        if not hasattr(self._tl, "map"):
            self._tl.map = thermal.ThermalMap(self._ref, self.cfg["map_name"])
        return self._tl.map

    def _tile_h(self, lat, lon):
        if self.dem is None or self._dem_ctx is None:
            return None
        h_take, elev, _ = self._dem_ctx
        g_ = self.dem.ground(lat, lon)
        if g_ is None or abs(g_ - elev) < float(self.cfg["dem_gate_m"]):
            return h_take
        return self.dem.height_above_ground(lat, lon, h_take, elev, float(self.cfg["dem_min_frac"]))

    def crop(self, tile_idx, g=None, q_m=None):
        return self._crop_at(*self._crop_geometry(tile_idx, g, q_m))

    def _crop_geometry(self, tile_idx, g, q_m):
        t = self.T.iloc[tile_idx]
        lat, lon = (t.lat_min + t.lat_max) / 2, (t.lon_min + t.lon_max) / 2
        size, gsd = self.cfg["crop_m"], self.cfg["crop_gsd"]
        hc = self._tile_h(lat, lon) if g is not None else None
        if hc is not None:
            r = hc / self._dem_ctx[2]
            g = g * r
            q_m = q_m * r if q_m else q_m
        if g is not None:
            size, gsd = max(self.cfg["crop_m"] / self.cfg["crop_gsd"] * g, self.cfg["crop_m"]), g
        if q_m:
            tile_m = (t.lat_max - t.lat_min) * 111320.0
            size = min(size, tile_m + q_m * self.cfg["crop_margin"])
        return lat, lon, size, gsd

    def _crop_at(self, lat, lon, size, gsd):
        _t_read0 = time.perf_counter()
        rgb = self._map(fine=bool(self.cfg.get("fine_map_src")) and gsd < self.cfg["crop_gsd"]).crop(lat, lon, size, size, gsd)
        la0, lo0 = offset_latlon(lat, lon, -size / 2, -size / 2)
        la1, lo1 = offset_latlon(lat, lon, size / 2, size / 2)
        gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.uint8)
        return gray, dict(lat_min=float(la0), lat_max=float(la1), lon_min=float(lo0), lon_max=float(lo1), _t_read=round(time.perf_counter() - _t_read0, 4))

    def query_images(self, rec):
        native = read_native(rec["image"])
        if native is None:
            raise ValueError("unreadable image")
        cam = rec["camera"]
        fov = 2 * np.degrees(np.arctan(cam["width"] / 2 / cam["f_px"]))
        conv = OB.Convention(0.0, "abs_pitch", "ps")
        native_gsd = rec["height_agl_m"] / cam["f_px"]
        self._g = matching_gsd(self.cfg, rec["height_agl_m"], cam["f_px"])
        self._rg = float(np.clip(native_gsd, 1.0, 8.0))
        h = float(rec["height_agl_m"])
        plan = tuple((g, uav_position.Preprocess((cam["width"], cam["height"]), h, (rec["attitude_deg"]["yaw"] + 180.0) % 360.0, g, fov).shape) for g in (self._rg, self._g))
        r1, r05 = (OB.Rectified(native, rec, conv, g, shape) for g, shape in plan)
        self._rq = r05
        return r1.image, r05.image

    def thr_of(self, rank, stage_name):
        if rank <= self.cfg["topk"] and stage_name == "top5":
            t = self.cfg["accept_thr"]
        else:
            t = self.cfg["fallback_accept_thr"]
        lo = os.environ.get("NADIR_LOWALT_THR")
        if lo and self._alt is not None and float(self._alt) < float(lo.split(":")[1]):
            t = int(round(t * float(lo.split(":")[0])))
        return t

    def infer(self, query, remaining, emit):
        try:
            return self._pass(query, remaining, emit)
        except torch.cuda.OutOfMemoryError as e:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            return dict(status="no_match", debug=dict(oom=True, oom_msg=str(e)[:200], stage_reached="oom"))

    def _frame_prefix(self, rec):
        self._alt = rec["height_agl_m"]
        _ma = os.environ.get("NADIR_ADAPTER_MAX_ALT")
        if _ma:
            import swap_bb as _sb
            _sb.BYPASS = float(rec["height_agl_m"]) >= float(_ma)
            print("ADAPTER_BYPASS", int(_sb.BYPASS), rec.get("name"), file=sys.stderr, flush=True)
        chk = self.cfg["takeoff_elev_check_m"]
        te_ok = takeoff_elev_usable(rec.get("takeoff_elev_m"), chk)
        self._dem_ctx = None if (self.dem is None or not te_ok) else (float(rec.get("height_takeoff_m", rec["height_agl_m"])), float(rec["takeoff_elev_m"]), float(rec["height_agl_m"]))
        self._hnote = dict(takeoff_elev=("missing" if self.dem is not None and self._dem_ctx is None else None))
        self._tilt_memo = []
        if self._dem_ctx is not None and rec.get("prior_lat") is not None:
            offsets = np.linspace(-15000, 15000, 31)
            la, lo = offset_latlon(rec["prior_lat"], rec["prior_lon"], offsets[None, :], offsets[:, None])
            gs = self.dem.ground_many(la, lo)
            gs = gs[np.isfinite(gs)]
            el = self._dem_ctx[1]
            if gs.size and not (gs.min() - float(chk) <= el <= gs.max() + float(chk)):
                self._hnote.update(takeoff_elev="implausible", takeoff_elev_m=el, dem_range_m=[round(min(gs), 1), round(max(gs), 1)])
                self._dem_ctx = None

    def _pass(self, query, remaining, emit):
        _emit0, _em = emit, {"conf": None}
        def emit(v):
            if isinstance(v, dict) and v.get("status") == "matched": _em["conf"] = float(v.get("confidence") or 0)
            _emit0(v)
        me, mm = self.me, self.mm
        t_start = time.perf_counter()
        dbg = dict(stages={})
        stage = lambda name, t0: dbg["stages"].__setitem__(name, round(time.perf_counter() - t0, 3))
        rec = query
        self._frame_prefix(rec)
        t0 = time.perf_counter()
        q1, q05 = self.query_images(rec)
        stage("decode_preprocess", t0)
        t0 = time.perf_counter()
        top, _rs = self.retrieve(q1, rec)
        stage("retrieval", t0)
        dbg["retrieval_top"] = [self.tid[int(i)] for i in top]

        futures = {}

        def want(lo, hi):
            for r in range(lo, min(hi, len(top)) + 1):
                ti = int(top[r - 1])
                if ti not in futures:
                    footprint_m = float(max(q05.shape)) * (self._g if self._g is not None else self.cfg["crop_gsd"])
                    geometry = self._crop_geometry(ti, self._g, footprint_m)
                    futures[ti] = self.pool.submit(self._crop_at, *geometry)
        want(1, self.cfg["topk"])
        entries = []
        vcands = []
        best = {"inl": -1}
        near = {"inl": -1}
        qshape = q05.shape
        t_match = t_crop = 0.0

        def ambiguous(b, rivals_ok=None):
            if rivals_ok is None:     # audit 5 Dec fine_over ambiguity_rivals_ok (default off = old): only gate-passing rivals count, on every veto
                rivals_ok = bool(self.cfg.get("ambiguity_rivals_ok"))
            if b["inl"] < 0:
                return False
            cam = rec["camera"]; sg = float(np.hypot(8.0, 3.0 * max(float(rec["height_agl_m"]), 100.0) / float(cam["f_px"])))
            dmin = float(self.cfg["ambiguity_min_sigma"]) * sg
            la0, lo0 = uav_position.ground_point(b["res"]["H"], b.get("qshape", qshape), b["tile"], b["shape"])
            far = 0
            for c in dbg.get("candidates", []):
                if c.get("glat") is None or (rivals_ok and not c.get("ok")):
                    continue
                if np.hypot((c["glat"] - la0) * 111320.0, (c["glon"] - lo0) * 111320.0 * np.cos(np.radians(la0))) > dmin:
                    far = max(far, c["inliers"])
            b["far"] = far
            return far >= self.cfg["ambiguity_rho"] * b["inl"]

        def candidate(rank, stage_name):
            nonlocal best, t_match, t_crop
            ti = int(top[rank - 1])
            fut = futures[ti]
            t0 = time.perf_counter()
            gray, tile = fut.result()
            cw = time.perf_counter() - t0
            t_crop += cw
            cr = float(tile.get("_t_read") or 0.0)
            self.last_crop_wait_s = max(min(cw, 8.0), 0.5 * self.last_crop_wait_s)
            self.last_crop_read_s = max(min(cr, 8.0), 0.5 * self.last_crop_read_s)
            t0 = time.perf_counter()
            me.EDM_W, me.EDM_H = fit_canvas(q05.shape[0], q05.shape[1])
            res, nwin = mm.match_candidate(self.match, "loftr", q05, gray, self.cfg["early_exit"], "grid")
            me.EDM_W, me.EDM_H = 640, 480
            dt = time.perf_counter() - t0
            t_match += dt
            self.last_candidate_s = max(min(dt, 8.0), 0.5 * self.last_candidate_s)
            ok = res["H"] is not None and homography_ok(res["H"], qshape[1], qshape[0], gray.shape[1], gray.shape[0])
            sim = homography_similarity(res["H"], qshape[1], qshape[0]) if ok else None
            ok = ok and self.gate_ok(res["H"], qshape[1], qshape[0], res["inliers"])
            thr = self.thr_of(rank, stage_name)
            entries.append((stage_name, rank, res["inliers"], ok))
            if res["H"] is not None and res["inliers"] >= 12:
                vcands.append((res["inliers"], ti, np.asarray(res["H"], np.float64), rank, stage_name, None, res, tile, gray, q05, self._rq, self._g, bool(ok)))
            gpos = {}
            if res["H"] is not None:
                try:
                    _g = uav_position.ground_point(res["H"], qshape, tile, gray.shape); gpos = dict(glat=round(float(_g[0]), 7), glon=round(float(_g[1]), 7))
                except Exception:
                    gpos = {}
            dbg.setdefault("candidates", []).append(dict(stage=stage_name, rank=rank, tile=self.tid[ti], inliers=res["inliers"], ok=bool(ok), s=round(dt, 3), cw=round(cw, 3), cr=round(cr, 3), **gpos,
                                                         **({} if sim is None else dict(h_scale=round(sim[0], 3), h_rot=round(sim[1], 1))), **({} if res.get("pooled_inl") is None else dict(pooled=res["pooled_inl"])), **({} if res.get("nwin") is None else dict(nwin=res["nwin"]))))
            if ok and res["inliers"] >= thr and res["inliers"] > best["inl"]:
                best = dict(inl=res["inliers"], res=res, tile=tile, shape=gray.shape, rank=rank, stage=stage_name, policy="grid", tile_id=self.tid[ti], gray=gray)
                if not ambiguous(best):
                    emit(self.result(best, rec, dbg))
            elif stage_name == "top5" and ok and self.cfg["two_pass_min"] <= res["inliers"] < thr and res["inliers"] > near["inl"]:
                near.update(inl=res["inliers"], res=res, tile=tile, gray=gray, rank=rank, ti=ti, raw=(gray, q05, self._rq, self._g))
            return ok

        def second_pass():
            nonlocal best, t_match
            H, gray = near["res"]["H"], near["gray"]
            h, w = qshape
            c = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), np.asarray(H, np.float64)).reshape(-1, 2)
            cx, cy = c.mean(0)
            half_w, half_h = (max(self.cfg["two_pass_margin"] * (c[:, 0].max() - c[:, 0].min()), w) / 2, max(self.cfg["two_pass_margin"] * (c[:, 1].max() - c[:, 1].min()), h) / 2)
            x0, y0 = int(max(0, round(cx - half_w))), int(max(0, round(cy - half_h)))
            x1, y1 = int(min(gray.shape[1], round(cx + half_w))), int(min(gray.shape[0], round(cy + half_h)))
            if x1 - x0 < w // 2 or y1 - y0 < h // 2:
                return
            sub = gray[y0:y1, x0:x1]
            t0 = time.perf_counter()
            res, _ = mm.match_candidate(self.match, "loftr", q05, sub, self.cfg["early_exit"], "grid")
            t_match += time.perf_counter() - t0
            info = dict(rank=near["rank"], first=near["inl"], second=res["inliers"], box=[x0, y0, x1, y1], accepted=False, **({} if res.get("nwin") is None else dict(nwin=res["nwin"])))
            dbg["two_pass"] = info
            if res["H"] is None:
                return
            res = dict(res)
            res["H"] = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]]) @ np.asarray(res["H"], np.float64)
            if len(res.get("inlier_pts", [])):
                pts = np.array(res["inlier_pts"], float)
                pts[:, 2] += x0
                pts[:, 3] += y0
                res["inlier_pts"] = pts
            info["h_scale"], info["h_rot"] = (round(v, 3) for v in homography_similarity(res["H"], w, h))
            ok2 = bool(homography_ok(res["H"], w, h, gray.shape[1], gray.shape[0]) and self.gate_ok(res["H"], w, h))
            if res["inliers"] >= 12:
                vcands.append((res["inliers"], near["ti"], np.asarray(res["H"], np.float64), near["rank"], "two_pass", None, res, near["tile"], *near["raw"], ok2))
            if ok2 and res["inliers"] >= self.thr_of(near["rank"], "top5"):
                best = dict(inl=res["inliers"], res=res, tile=near["tile"], shape=gray.shape, rank=near["rank"], stage="two_pass", policy="grid", tile_id=self.tid[int(top[near["rank"] - 1])], gray=near["gray"])
                info["accepted"] = True
                if not ambiguous(best):
                    emit(self.result(best, rec, dbg))

        def can_continue():
            return remaining() > 1.5 * self.last_candidate_s + 0.5

        def verify_pass(key, rule, any_rank=False):
            nonlocal best
            va = rule
            t0 = time.perf_counter()
            vtop = sorted(vcands, key=lambda c: -c[0])[:max(8, int(self.cfg["z_rescue_pool"]))]
            cut = []

            def vz(c):
                if remaining() <= 0:
                    cut.append(c[3])
                    return float("nan")
                return verify_z(c[9], c[8], c[2])
            with ThreadPoolExecutor(int(self.cfg["verify_threads"])) as ex:
                zs = list(ex.map(vz, vtop))
            ok_i = [i for i, c in enumerate(vtop) if (any_rank or i < 8) and c[12] and c[0] >= va[0] and np.isfinite(zs[i])]
            info = dict(z=[None if not np.isfinite(z) else round(z, 2) for z in zs], inliers=[c[0] for c in vtop], accepted=False,
                        cands=[[int(c[3]), c[4], c[5]] for c in vtop], gate=[c[12] for c in vtop])
            if cut:
                info["cut"] = len(cut)
            if ok_i:
                b = max(ok_i, key=lambda i: zs[i])
                cam = rec["camera"]; sg = float(np.hypot(8.0, 3.0 * max(float(rec["height_agl_m"]), 100.0) / float(cam["f_px"])))
                dmin = float(self.cfg["ambiguity_min_sigma"]) * sg

                def gp(c):
                    try:
                        return uav_position.ground_point(c[2], c[9].shape, c[7], c[8].shape)
                    except Exception:
                        return None
                g0 = gp(vtop[b])
                def is_far(c):
                    g = gp(c)
                    if g0 is None or g is None:
                        return True
                    return np.hypot((g[0] - g0[0]) * 111320.0, (g[1] - g0[1]) * 111320.0 * np.cos(np.radians(g0[0]))) > dmin
                far = max([zs[i] for i, c in enumerate(vtop) if i != b and np.isfinite(zs[i]) and is_far(c)] + [-9.0])
                if zs[b] >= va[1]:
                    c = vtop[b]
                    best = dict(inl=c[0], res=c[6], tile=c[7], shape=c[8].shape, rq=c[10], g=c[11], rank=c[3], stage="verify", policy="grid", tile_id=self.tid[c[1]], gray=c[8], qshape=c[9].shape)
                    info.update(accepted=True, rank=c[3], stage=c[4], look=c[5], far=round(far, 2))
                    if ambiguous(best, rivals_ok=True):
                        info.update(accepted=False, vetoed_far=best.get("far"))
                        dbg["ambiguous_far"] = best.get("far")
                        best = {"inl": -1}
            info["s"] = round(time.perf_counter() - t0, 3)
            dbg[key] = info
            return bool(info["accepted"])

        for rank in range(1, min(self.cfg["topk"], len(top)) + 1):
            if not can_continue():
                break
            candidate(rank, "top5")
        if best["inl"] < 0 and near["inl"] >= 0 and can_continue():
            second_pass()
        if best["inl"] < 0 and vcands and remaining() > float(self.cfg["z_rescue_mid_min_s"]):
            if verify_pass("verify_mid", self.cfg["z_rescue_accept"]):
                emit(self.result(best, rec, dbg))
        if best["inl"] < 0:
            lo, hi = self.cfg["fallback_ranks"]
            want(lo, hi)
            for rank in range(lo, min(hi, len(top)) + 1):
                if not can_continue():
                    break
                candidate(rank, "fallback")
        for f in futures.values():
            f.cancel()
        dbg["stages"]["crops_wait"] = round(t_crop, 3)
        dbg["stages"]["matching"] = round(t_match, 3)
        dbg["candidates_matched"] = len(entries)
        dbg["total_s"] = round(time.perf_counter() - t_start, 3)
        dbg["stage_reached"] = entries[-1][0] if entries else "none"
        if best["inl"] >= 0 and best.get("stage") != "verify" and ambiguous(best):
            dbg["ambiguous_far"] = best.get("far")
            best = {"inl": -1}
        vl = self.cfg["z_rescue_late"]
        if best["inl"] < 0 and vcands and remaining() > 0:
            verify_pass("verify_late", [vl[0], vl[1], None], any_rank=True)
        if best["inl"] < 0:
            dbg["answer"] = None
            if dbg.get("ambiguous_far") is not None and _em["conf"] is not None:
                dbg["revoked"] = _em["conf"]
                return dict(status="no_match", revoke=True, debug=dbg)
            rw = self.cfg["revoke_weak"]
            if _em["conf"] is not None and _em["conf"] < rw:
                dbg["revoked"] = _em["conf"]
                return dict(status="no_match", revoke=True, debug=dbg)
            return dict(status="no_match", debug=dbg)
        return self.result(best, rec, dbg, final=True)

    @staticmethod
    def ray_scale_raw(H, qshape):
        try:
            sc = homography_similarity(H, qshape[1], qshape[0])[0]
            return sc if np.isfinite(sc) and sc > 0 else 1.0
        except Exception:
            return 1.0

    def height_variants(self, H, qshape, rec):
        raw = self.ray_scale_raw(H, qshape)
        h = float(rec["height_agl_m"])
        return dict(h_given=round(h, 2), h_matched=round(h * float(np.clip(raw, 0.6, 1.6)), 2), ray_scale_raw=round(float(raw), 4))

    _TILT_NOTES = ("tilt_refined", "tilt_refine_error", "tilt_rms3", "tilt_rmsp", "tilt_dem_rejected", "tilt_var")

    def _image_tilt(self, best, rq):
        memo = getattr(self, "_tilt_memo", None)
        if memo is None:
            memo = self._tilt_memo = []
        g_ = (best.get("g"), self._g)
        for res_, rq_, gk, val, notes in memo:
            if res_ is best["res"] and rq_ is rq and gk == g_:
                self._hnote.update(notes)
                return None if val is None else np.array(val, copy=True)
        before = {k: self._hnote[k] for k in self._TILT_NOTES if k in self._hnote}
        val = self._image_tilt_impl(best, rq)
        notes = {k: self._hnote[k] for k in self._TILT_NOTES if k in self._hnote and (k not in before or self._hnote[k] is not before[k])}
        memo.append((best["res"], rq, g_, None if val is None else np.array(val, copy=True), notes))
        return val

    def _image_tilt_impl(self, best, rq):
        pts = np.asarray(best["res"].get("inlier_pts", []), float).reshape(-1, 4)
        if len(pts) < 30:
            return None
        th, tw = best["shape"][:2]
        g = ((best["tile"]["lat_max"] - best["tile"]["lat_min"]) * 111320.0 / th) if self.dem is not None else (best.get("g") or self._g or self.cfg["crop_gsd"])
        t_ = best["tile"]; clat, clon = (t_["lat_min"] + t_["lat_max"]) / 2, (t_["lon_min"] + t_["lon_max"]) / 2
        try:
            crop = best.get("gray")
            if crop is None or tuple(crop.shape[:2]) != (th, tw):
                crop = self._map().crop(clat, clon, tw * g, th * g, g)
            crop = crop if crop.ndim == 2 else crop.mean(-1)
            if crop.shape[:2] != (th, tw):
                crop = cv2.resize(crop.astype(np.float32), (int(tw), int(th)))
            mr = _refine_matches(_tilt_desc(rq.image), _tilt_desc(crop), pts[:, :2], pts[:, 2:])
            ok_ = np.isfinite(mr[:, 0])
            qp = self.cfg["image_tilt_quality_pct"]
            if ok_.sum() > 50:
                qv = _refine_matches.quality
                ok_ = ok_ & (qv >= np.percentile(qv[ok_], float(qp)))
            self._hnote["tilt_refined"] = int(ok_.sum())
            if ok_.sum() >= 30:
                pts = np.c_[pts[ok_, :2], mr[ok_]]
        except Exception as exc:
            self._hnote["tilt_refine_error"] = type(exc).__name__
        obj = np.c_[(th / 2 - pts[:, 3]) * g, (pts[:, 2] - tw / 2) * g, np.zeros(len(pts))]
        img = np.asarray(rq.to_original(pts[:, :2]), np.float64)
        if self.dem is not None:
            la = clat + obj[:, 0] / 111320.0; lo = clon + obj[:, 1] / (111320.0 * math.cos(math.radians(clat)))
            g0 = self.dem.ground(clat, clon)
            gz = None
            if g0 is not None:
                elevations = self.dem.ground_many(la, lo)
                gz = np.where(np.isfinite(elevations), g0 - elevations, 0.0)
            if gz is not None:
                obj[:, 2] = gz
                Rw0 = rq.R.T; rv0, _ = cv2.Rodrigues(Rw0); tv0 = -Rw0 @ np.array([0.0, 0.0, -float(rq.h)])
                ok3, rv3, tv3 = cv2.solvePnP(obj, img, rq.K, None, rv0, tv0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok3:
                    try:
                        pr3_, _ = cv2.projectPoints(obj, rv3, tv3, rq.K, None); rms3_ = float(np.sqrt(np.mean(np.sum((pr3_.reshape(-1, 2) - img) ** 2, 1))))
                        objp_ = obj.copy(); objp_[:, 2] = 0.0; rmsp_ = None
                        okp_, rvsp_, tvsp_, _ = cv2.solvePnPGeneric(objp_, img, rq.K, None, flags=cv2.SOLVEPNP_IPPE)
                        for rv_, tv_ in zip(rvsp_ or [], tvsp_ or []):
                            if (-cv2.Rodrigues(rv_)[0].T @ tv_.ravel())[2] >= 0: continue
                            rv2_, tv2_ = cv2.solvePnPRefineLM(objp_, img, rq.K, None, rv_.copy(), tv_.copy()); prp_, _ = cv2.projectPoints(objp_, rv2_, tv2_, rq.K, None)
                            r_ = float(np.sqrt(np.mean(np.sum((prp_.reshape(-1, 2) - img) ** 2, 1)))); rmsp_ = r_ if rmsp_ is None else min(rmsp_, r_)
                        self._hnote["tilt_rms3"] = round(rms3_, 3); self._hnote["tilt_rmsp"] = None if rmsp_ is None else round(rmsp_, 3)
                        if rmsp_ is not None and rmsp_ < rms3_:
                            ok3 = False; obj[:, 2] = 0.0; self._hnote["tilt_dem_rejected"] = True
                    except Exception:
                        pass
                if ok3:
                    try:
                        pr_, J_ = cv2.projectPoints(obj, rv3, tv3, rq.K, None); r_ = img - pr_.reshape(-1, 2)
                        s2_ = float((r_ ** 2).sum() / max(2 * len(img) - 6, 1)); C_ = s2_ * np.linalg.inv(J_[:, :6].T @ J_[:, :6])
                        self._hnote["tilt_var"] = float(np.degrees(np.sqrt(max(C_[0, 0] + C_[1, 1], 0))) ** 2 / 2)
                    except Exception:
                        pass
                    return np.degrees(cv2.Rodrigues(rq.R.T @ cv2.Rodrigues(rv3)[0].T)[0].ravel())[:2]
        obj[:, 2] = 0.0
        ok, rvs, tvs, _ = cv2.solvePnPGeneric(obj, img, rq.K, None, flags=cv2.SOLVEPNP_IPPE)
        bestp = None
        for rv, tv in zip(rvs or [], tvs or []):
            Rw2c, _ = cv2.Rodrigues(rv)
            if (-Rw2c.T @ tv.ravel())[2] >= 0:
                continue
            rv2, tv2 = cv2.solvePnPRefineLM(obj, img, rq.K, None, rv.copy(), tv.copy())
            pr, _ = cv2.projectPoints(obj, rv2, tv2, rq.K, None)
            rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
            if bestp is None or rep < bestp[0]:
                bestp = (rep, cv2.Rodrigues(rv2)[0], rv2, tv2)
        if bestp is None:
            return None
        try:
            pr_, J_ = cv2.projectPoints(obj, bestp[2], bestp[3], rq.K, None); r_ = img - pr_.reshape(-1, 2)
            s2_ = float((r_ ** 2).sum() / max(2 * len(img) - 6, 1)); C_ = s2_ * np.linalg.inv(J_[:, :6].T @ J_[:, :6])
            self._hnote["tilt_var"] = float(np.degrees(np.sqrt(max(C_[0, 0] + C_[1, 1], 0))) ** 2 / 2)
        except Exception:
            pass
        d = np.degrees(cv2.Rodrigues(rq.R.T @ bestp[1].T)[0].ravel())
        return d[:2]

    def result(self, best, rec, dbg, final=False):
        rq = best["rq"] if best.get("rq") is not None else self._rq
        k = 1.0
        ray = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], k)
        if self.dem is not None and self._dem_ctx is not None:
            hg = self._tile_h(ray["ground_lat"], ray["ground_lon"])
            if hg is not None and rq.h > 0:
                k = k * hg / float(rq.h)
                ray = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], k)
        itw = self.cfg["image_tilt_weight"]
        try:
            d_img = self._image_tilt(best, rq)
            self._hnote["image_tilt_deg"] = None if d_img is None else [round(float(v), 3) for v in d_img]
            wf = self.cfg["image_tilt_weight_frame"]
            if self._hnote.get("tilt_var") is not None:
                bi = sum(float(rq.h) >= b_ for b_ in wf["bands"]); si = float(wf["s_imu"][bi]); itw = si * si / (si * si + float(wf["cal"][bi]) * float(self._hnote["tilt_var"]))
                self._hnote["image_tilt_w"] = round(itw, 3)
            if d_img is not None and float(np.hypot(*d_img)) <= float(self.cfg["image_tilt_max_deg"]):
                Rf = rq.R @ cv2.Rodrigues(np.radians([float(itw) * d_img[0], float(itw) * d_img[1], 0.0]))[0]
                r3 = Rf[:, 2]; ne_f = rq.h * r3[:2] / r3[2]; ne_0 = np.asarray(rq.axis_ne, float)
                lat_, lon_ = offset_latlon(ray["lat"], ray["lon"], -(ne_f[1] - ne_0[1]) * k, -(ne_f[0] - ne_0[0]) * k)
                ray = dict(ray, lat=float(lat_), lon=float(lon_))
                self._hnote["image_tilt_used"] = True
        except Exception as exc:
            self._hnote["image_tilt_error"] = type(exc).__name__
        scm = self.cfg["scale_consistency_max"]
        raw = self.ray_scale_raw(best["res"]["H"], (2 * rq.centre[1], 2 * rq.centre[0]))
        self._hnote["scale_raw"] = round(float(raw), 4)
        if abs(raw - 1.0) > float(scm):
            k = k * float(np.clip(raw, 0.6, 1.6))
            ray = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], k)
            self._hnote["image_height_used"] = True
        thr = self.cfg["rot_turn_min_deg"]
        try:
            rot = float(homography_similarity(best["res"]["H"], 2 * rq.centre[0], 2 * rq.centre[1])[1])
        except Exception:
            rot = 0.0
        roll_ = (float(rec["attitude_deg"]["roll"]) + 180.0) % 360.0 - 180.0 if rec.get("attitude_deg") else 0.0
        rot_d = rot - float(self.cfg["rot_roll_slope"]) * roll_
        gate_roll = self.cfg["rot_guard_max_roll"]
        fire = bool(np.isfinite(rot_d) and abs(rot_d) > float(thr) and not abs(roll_) > float(gate_roll))
        rot_log = dict(rot_deg=round(rot, 2), rot_detrended=round(float(rot_d), 2), roll=round(roll_, 1), turned=fire)
        if fire:
            rot = rot_d
            ray = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], k, rot)
        tilt = float(np.degrees(np.arccos(np.clip(rq.R[2, 2], -1.0, 1.0))))
        out = dict(status="matched", latitude=ray["lat"], longitude=ray["lon"], confidence=float(best["inl"]))
        if final:
            pnp = None
            try:
                crop_gsd = ((best["tile"]["lat_max"] - best["tile"]["lat_min"]) * 111320.0 / best["shape"][0]
                            if self.dem is not None else (best.get("g") or self._g or self.cfg["crop_gsd"]))
                pnp = OB.position_pnp(best["res"].get("inlier_pts", []), rq, best["tile"], best["shape"], crop_gsd)
            except Exception:
                pass
            hm = self.height_variants(best["res"]["H"], (2 * rq.centre[1], 2 * rq.centre[0]), rec)
            given = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], 1.0)
            matched = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], hm["ray_scale_raw"])
            hm["ray_given"] = {c: given[c] for c in ("lat", "lon")}
            hm["ray_matched"] = {c: matched[c] for c in ("lat", "lon")}
            out["debug"] = dict(dbg, answer=dict(rank=best["rank"], stage=best["stage"], policy=best["policy"], inliers=best["inl"], height_match=dict(ray_scale=round(k, 4), **hm), ray=ray, pnp=pnp, pnp_fallback=pnp is None, tilt_deg=round(tilt, 2), rot_guard=rot_log, height_notes=dict(self._hnote),
                                                valid_fraction=rq.valid_fraction, ground_lat=ray["ground_lat"], ground_lon=ray["ground_lon"]))
        return out
