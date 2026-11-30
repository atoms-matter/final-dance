"""The IR pipeline as one in-process engine for nadir/deadline_runner.py (factory: nadir.ir_engine:make): models and the map are loaded once at startup, then per image
(one budget, every stage inside it):  decode -> preprocess (1 m/px for retrieval, 0.5 m/px for matching) -> G flat retrieval (CFOG 4 m, CFOG 2 m, structural 2 m, MegaLoc + shared
VLAD, weighted RRF) -> 600 m crops cut from ref.tif -> MINIMA-LoFTR fp16 on the top-5 (grid windows, early exit) -> ranks 6-20 if the best top-5 is under the accept threshold ->
the centre-window fallback if still unanswered -> accept -> UAV position (nadir/uav_position.py). Settings: nadir/ir_default.py (config keys override them).

reference = a directory built by scripts/build_ir_index.py (reference_map/<name>/ref.tif + index/). config: minima_repo (default $MINIMA_REPO or ~/MINIMA), whole_map (true = no prior,
every tile is a candidate; default false = the manifest's prior_lat / prior_lon, 5 km), map_name, plus any ir_default constant in lower case.
A manifest row (truth-free): name, image (native thermal image), camera {width, height, f_px, cx, cy, dist}, attitude_deg {yaw, pitch, roll} (PS mount convention),
height_takeoff_m, height_agl_m, optionally prior_lat / prior_lon. The north-up rotation of the image uses the image-up azimuth = body yaw + 180 (nadir.position.CAMERA_TO_BODY),
the scale uses the native intrinsics and height_agl_m.
infer() returns {status, latitude, longitude, confidence, debug}; a verified proposal is emitted as soon as one exists, so a deadline keeps it.
"""
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nadir import ir_default as D
from nadir import io as nio
from nadir import oblique as OB
from nadir import thermal, uav_position
from nadir.determinism import deterministic_scope
from nadir.geo import dist_to_bounds_m, homography_ok, offset_latlon

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before the first CUDA call: deterministic cuBLAS for the retrieval (see nadir.determinism)


def read_native(path, mode="percentile"):
    """The native frame as uint8. 8-bit files read as before (cv2 grayscale). 16-bit files (P4: non-radiometric, arbitrary offset / gain): "percentile" = linear stretch of the 1st-99th
    percentile to 0-255 (per frame); "top8" = what cv2.IMREAD_GRAYSCALE does to a 16-bit PNG (the high byte only)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint16:
        return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img.ndim == 3:
        img = img[..., 0]
    if mode == "top8":
        return (img >> 8).astype(np.uint8)
    lo, hi = np.percentile(img, (1, 99))
    return np.clip((img.astype(np.float32) - lo) / max(float(hi - lo), 1.0) * 255.0, 0, 255).astype(np.uint8)


class Engine:
    def __init__(self, reference, config=None):
        import match_edm as me
        import match_minima as mm
        from build_queries_visloc import preprocess
        from build_ir_index import BLOCKS, load_state
        from eval_g_retrieval import wrrf
        from nadir.ir_scores import GradientScorer
        from retrieve_shared_vlad import shared_vlad
        self.cfg = {k.lower(): v for k, v in vars(D).items() if k.isupper()}
        self.cfg.update(config or {})
        self.me, self.mm, self.preprocess, self.wrrf = me, mm, preprocess, wrrf
        ref = Path(reference)
        self.whole_map = bool(self.cfg.get("whole_map", False))
        t0 = time.perf_counter()
        idx = nio.load_json(ref / "index" / "tiles.json")
        self.tid = idx["order"]
        self.T = pd.DataFrame([idx["tiles"][t] for t in self.tid])
        z = np.load(ref / "index" / "descriptors.npz")
        self.tdesc = [z["megaloc"], z["vlad11"], z["vlad8"]]
        self.map = thermal.ThermalMap(str(ref), self.cfg.get("map_name", "changsha"))
        self.embed = shared_vlad(BLOCKS, state=load_state(ref / "index" / "vlad_state.npz"))
        self.tmp = tempfile.mkdtemp(prefix="ir_engine_")
        self._ref, self._tl = str(ref), threading.local()
        self.pool = ThreadPoolExecutor(max_workers=3)  # crops are cut from ref.tif in the background while the GPU matches the previous candidates
        with deterministic_scope():
            self.embed([self._write_png(np.zeros((256, 256), np.uint8), "warm")], batch=1)  # loads MegaLoc once
            self.scorers = dict(cfog4=GradientScorer("cfog", self.map, 4.0, self.T, self.whole_map), cfog2=GradientScorer("cfog", self.map, 2.0, self.T, self.whole_map),
                                struct2=GradientScorer("structural", self.map, 2.0, self.T, self.whole_map))
        cwd = os.getcwd()
        self.match = mm.load_matcher(self.cfg.get("minima_repo") or os.environ.get("MINIMA_REPO") or str(Path.home() / "MINIMA"), "loftr", 0.2)
        os.chdir(cwd)
        if self.cfg["fp16"]:
            mm.autocast_fp16(self.match)
        mm.minima_pairs(self.match, np.zeros((me.EDM_H, me.EDM_W), np.uint8), np.zeros((me.EDM_H, me.EDM_W), np.uint8), "loftr")
        self.startup_s = time.perf_counter() - t0
        self.last_candidate_s = 1.0
        self._g, self._rg = None, 1.0  # this frame's matching / retrieval gsd under scale = "adaptive" (None: the fixed crop_gsd / 1 m)

    # ------------------------------------------------------------------ helpers
    def _write_png(self, img, name):
        p = os.path.join(self.tmp, f"{name}.png")
        cv2.imwrite(p, img)
        return p

    def _map(self):
        """a ThermalMap per thread (each owns its file handle)."""
        if threading.current_thread() is threading.main_thread():
            return self.map
        if not hasattr(self._tl, "map"):
            self._tl.map = thermal.ThermalMap(self._ref, self.cfg.get("map_name", "changsha"))
        return self._tl.map

    def crop(self, tile_idx, g=None):
        """(gray crop as the matcher reads it, tile dict of its bounds): the 600 m square around the tile centre at 0.5 m/px, as scripts/build_ir_crops.py cuts it."""
        t = self.T.iloc[tile_idx]
        lat, lon = (t.lat_min + t.lat_max) / 2, (t.lon_min + t.lon_max) / 2
        size, gsd = self.cfg["crop_m"], self.cfg["crop_gsd"]
        if g is not None:  # adaptive scale: the same crop in pixels (crop_m / crop_gsd) at the query's matching gsd
            size, gsd = self.cfg["crop_m"] / self.cfg["crop_gsd"] * g, g
        rgb = self._map().crop(lat, lon, size, size, gsd)
        la0, lo0 = offset_latlon(lat, lon, -size / 2, -size / 2)
        la1, lo1 = offset_latlon(lat, lon, size / 2, size / 2)
        return np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.uint8), dict(lat_min=float(la0), lat_max=float(la1), lon_min=float(lo0), lon_max=float(lo1))

    def query_images(self, rec):
        """(north-up 1 m/px query for the retrieval, north-up query at crop_gsd m/px for the matching) from the native image: scale from the native intrinsics and height_agl_m,
        rotation by the image-up azimuth (body yaw + 180 in the PS mount convention)."""
        native = read_native(rec["image"], self.cfg.get("input_16bit", "percentile"))
        if native is None:
            raise ValueError("unreadable image")
        cam = rec["camera"]
        fov = 2 * np.degrees(np.arctan(cam["width"] / 2 / cam["f_px"]))
        self._g, self._rg = None, 1.0
        mode = self.cfg.get("oblique")
        if mode:  # Thermal-Oblique (nadir/oblique.py): the CSV yaw is the image-up azimuth already
            conv = OB.Convention(self.cfg.get("oblique_yaw_offset", 0.0), self.cfg.get("oblique_depression", "abs_pitch"), self.cfg.get("oblique_convention", "gimbal"))
            if mode == "a":  # unchanged pipeline: the nadir assumption
                heading = (rec["attitude_deg"]["yaw"] + conv.yaw_offset_deg) % 360.0
                return tuple(self.preprocess(native, rec["height_agl_m"], heading, g, fov) for g in (1.0, self.cfg["crop_gsd"]))
            plan = ((1.0, (240, 320)), (self.cfg["crop_gsd"], (480, 640)))
            if conv.kind == "ps" and self.cfg.get("scale") == "adaptive":  # the nadir path's scales and footprint-sized windows (the fixed 320 x 240 m windows suit a 1280 x 1024 camera at 200-330 m only)
                native_gsd = rec["height_agl_m"] / cam["f_px"]
                self._g = float(np.clip(native_gsd / self.cfg["adaptive_match_div"], self.cfg["crop_gsd"], 8.0))
                self._rg = float(np.clip(native_gsd, 1.0, 8.0))
                plan = tuple((g, uav_position.Preprocess((cam["width"], cam["height"]), rec["height_agl_m"], (rec["attitude_deg"]["yaw"] + 180.0) % 360.0, g, fov).shape) for g in (self._rg, self._g))
            r1, r05 = (OB.Rectified(native, rec, conv, g, shape) for g, shape in plan)
            self._rq = r05  # the window the matching sees: its pixel maps give the positions
            return r1.image, r05.image
        heading = (rec["attitude_deg"]["yaw"] + 180.0) % 360.0
        if self.cfg.get("scale") == "adaptive":  # the matching gsd follows the query's native ground sampling (crop_gsd up to 8 m), the retrieval gsd = max(1, native)
            native_gsd = rec["height_agl_m"] / cam["f_px"]
            self._g = float(np.clip(native_gsd / self.cfg["adaptive_match_div"], self.cfg["crop_gsd"], 8.0))
            self._rg = float(np.clip(native_gsd, 1.0, 8.0))
            return tuple(self.preprocess(native, rec["height_agl_m"], heading, g, fov) for g in (self._rg, self._g))
        return tuple(self.preprocess(native, rec["height_agl_m"], heading, g, fov) for g in (1.0, self.cfg["crop_gsd"]))

    def retrieve(self, q1, rec):
        """G flat top-20 tile indices (into self.T) and their scores, from the north-up 1 m/px query."""
        bgr = cv2.cvtColor(q1, cv2.COLOR_GRAY2BGR)  # what cv2.imread gives for the gray PNG the batch pipeline reads
        prior = None
        if not self.whole_map and rec.get("prior_lat") is not None:
            prior = (rec["prior_lat"], rec["prior_lon"])
        with deterministic_scope():
            s4, s2, ss = (self.scorers[k].score(bgr, self._rg, prior, self.cfg.get("prior_radius_m", 5000.0), self.cfg["coarse_corr"]) for k in ("cfog4", "cfog2", "struct2"))
            qc = q1
            if self._g is not None:  # adaptive: the tile descriptors see 256 m, so the query's central desc_window_m at the retrieval gsd (the whole query if smaller)
                half = int(self.cfg["desc_window_m"] / self._rg / 2)
                cy, cx = q1.shape[0] // 2, q1.shape[1] // 2
                qc = q1[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
            qd = self.embed([self._write_png(qc, "q")], batch=1)
        T = self.T
        cand = np.arange(len(T)) if prior is None else np.flatnonzero(dist_to_bounds_m(prior[0], prior[1], T.lat_min.values, T.lat_max.values, T.lon_min.values, T.lon_max.values)
                                                                     <= self.cfg.get("prior_radius_m", 5000.0))
        z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
        desc = sum(z(t[cand] @ x[0]) for t, x in zip(self.tdesc, qd))
        sc = self.wrrf([(2, desc), (1, s2[cand]), (1, s4[cand]), (1, ss[cand])], 60)
        o = np.argsort(-sc)[:20]
        return cand[o], sc[o]

    # ------------------------------------------------------------------ one image
    def infer(self, query, remaining, emit):
        """A CUDA out-of-memory error inside a frame ends that frame as a logged no_match (debug.oom = True) and the run continues; it is never an engine error (which restarts the worker)."""
        try:
            return self._infer(query, remaining, emit)
        except torch.cuda.OutOfMemoryError as e:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            return dict(status="no_match", debug=dict(oom=True, oom_msg=str(e)[:200], stage_reached="oom"))

    def _infer(self, query, remaining, emit):
        me, mm = self.me, self.mm
        t_start = time.perf_counter()
        dbg = dict(stages={})
        stage = lambda name, t0: dbg["stages"].__setitem__(name, round(time.perf_counter() - t0, 3))
        rec = query
        t0 = time.perf_counter()
        q1, q05 = self.query_images(rec)
        stage("decode_preprocess", t0)
        t0 = time.perf_counter()
        top, _ = self.retrieve(q1, rec)
        stage("retrieval", t0)
        dbg["retrieval_top"] = [self.tid[int(i)] for i in top]

        futures = {}

        def want(lo, hi):
            for r in range(lo, min(hi, len(top)) + 1):
                ti = int(top[r - 1])
                if ti not in futures:
                    futures[ti] = self.pool.submit(self.crop, ti, self._g)
        want(1, self.cfg["topk"])
        entries = []  # (stage, rank, tile idx, result dict, crop tile, crop shape)
        best = {"inl": -1}
        qshape = q05.shape
        t_match = t_crop = 0.0

        def candidate(rank, policy, stage_name):
            nonlocal best, t_match, t_crop
            ti = int(top[rank - 1])
            t0 = time.perf_counter()
            gray, tile = futures[ti].result()
            t_crop += time.perf_counter() - t0
            t0 = time.perf_counter()
            res, nwin = mm.match_candidate(self.match, "loftr", q05, gray, self.cfg["early_exit"], policy)
            dt = time.perf_counter() - t0
            t_match += dt
            self.last_candidate_s = max(dt, 0.5 * self.last_candidate_s)
            ok = res["H"] is not None and homography_ok(res["H"], qshape[1], qshape[0], gray.shape[1], gray.shape[0])
            thr = self.cfg["accept_thr"] if rank <= self.cfg["topk"] and stage_name == "top5" else self.cfg["fallback_accept_thr"]
            entries.append((stage_name, rank, res["inliers"], ok))
            dbg.setdefault("candidates", []).append(dict(stage=stage_name, rank=rank, tile=self.tid[ti], inliers=res["inliers"], ok=bool(ok), s=round(dt, 3)))
            if ok and res["inliers"] >= thr and res["inliers"] > best["inl"]:
                best = dict(inl=res["inliers"], res=res, tile=tile, shape=gray.shape, rank=rank, stage=stage_name, policy=policy)
                emit(self.result(best, rec, qshape, dbg))  # a verified proposal: kept if the deadline hits
            return ok

        def can_continue():
            return remaining() > 1.5 * self.last_candidate_s + 0.5

        k = self.cfg["topk"]
        for rank in range(1, min(k, len(top)) + 1):
            if not can_continue():
                break
            candidate(rank, "grid", "top5")
        if best["inl"] < 0:  # the best top-5 candidate is under the accept threshold
            lo, hi = self.cfg["fallback_ranks"]
            want(lo, hi)
            for rank in range(lo, min(hi, len(top)) + 1):
                if not can_continue():
                    break
                candidate(rank, "grid", "fallback")
        if best["inl"] < 0 and self.cfg["centre_fallback"]:
            lo, hi = self.cfg["centre_ranks"]
            want(lo, hi)
            for rank in range(lo, min(hi, len(top)) + 1):
                if not can_continue():
                    break
                candidate(rank, "center_only", "centre")
        for f in futures.values():
            f.cancel()  # crops of candidates never matched (a deadline, an early answer)
        dbg["stages"]["crops_wait"] = round(t_crop, 3)  # time blocked on a crop the background threads had not finished
        dbg["stages"]["matching"] = round(t_match, 3)
        dbg["candidates_matched"] = len(entries)
        dbg["total_s"] = round(time.perf_counter() - t_start, 3)
        dbg["stage_reached"] = entries[-1][0] if entries else "none"
        if best["inl"] < 0:
            dbg["answer"] = None
            return dict(status="no_match", debug=dbg)
        return self.result(best, rec, qshape, dbg, final=True)

    def result_oblique(self, best, rec, dbg, final):
        """b: the ray-corrected position; c: planar PnP from the inliers (the ray position if it fails). Both are logged."""
        rq = self._rq
        ray = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"])
        try:
            pnp = OB.position_pnp(best["res"].get("inlier_pts", []), rq, best["tile"], best["shape"], self._g or self.cfg["crop_gsd"])
        except Exception:
            pnp = None
        use = pnp if (self.cfg["oblique"] == "c" and pnp is not None) else ray
        out = dict(status="matched", latitude=use["lat"], longitude=use["lon"], confidence=float(best["inl"]))
        if final:
            out["debug"] = dict(dbg, answer=dict(rank=best["rank"], stage=best["stage"], policy=best["policy"], inliers=best["inl"], ray=ray, pnp=pnp, pnp_fallback=pnp is None,
                                                valid_fraction=rq.valid_fraction, ground_lat=ray["ground_lat"], ground_lon=ray["ground_lon"]))
        return out

    def pnp(self, best, rec):
        """Planar PnP (IPPE) from the RANSAC inliers at this frame's matching gsd, or None."""
        cam = rec["camera"]
        fov = 2 * np.degrees(np.arctan(cam["width"] / 2 / cam["f_px"]))
        heading = (rec["attitude_deg"]["yaw"] + 180.0) % 360.0
        g = self._g or self.cfg["crop_gsd"]
        pre = uav_position.Preprocess((cam["width"], cam["height"]), rec["height_agl_m"], heading, g, fov)
        return uav_position.planar_pnp(best["res"].get("inlier_pts", []), best["tile"], best["shape"], g, rec, pre)

    def result(self, best, rec, qshape, dbg, final=False):
        if self.cfg.get("oblique") in ("b", "c"):
            return self.result_oblique(best, rec, dbg, final)
        mode = self.cfg["position"]  # camera_foot (alias camera) | pnp | centre
        pos = uav_position.uav_position(best["res"]["H"], qshape, best["tile"], best["shape"], rec, "centre" if mode == "centre" else "camera")
        pnp, pnp_err = None, None
        if mode == "pnp" or (final and not self.cfg.get("oblique")):
            try:  # the planar-PnP estimate: the answer under position = pnp, otherwise logged only; a diagnostic must never cost an answer
                pnp = self.pnp(best, rec)
            except Exception as exc:
                pnp_err = {"error": type(exc).__name__}
        lat, lon = (pnp["lat"], pnp["lon"]) if mode == "pnp" and pnp is not None else (pos["lat"], pos["lon"])  # no pose: the camera-foot position
        out = dict(status="matched", latitude=lat, longitude=lon, confidence=float(best["inl"]))
        if final:
            d = dict(dbg, answer=dict(rank=best["rank"], stage=best["stage"], policy=best["policy"], inliers=best["inl"],
                                      ground_lat=pos["ground_lat"], ground_lon=pos["ground_lon"], offset_n=pos["offset_n"], offset_e=pos["offset_e"]))
            if not self.cfg.get("oblique"):  # the nadir-preprocess PnP does not apply to an oblique frame
                d["pnp"] = pnp if pnp_err is None else pnp_err
            out["debug"] = d
        return out


def make(reference, config):
    return Engine(reference, config)
