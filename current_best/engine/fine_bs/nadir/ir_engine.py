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
import json
import math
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
from nadir.geo import dist_to_bounds_m, homography_ok, meters_per_deg, offset_latlon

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
    lo, hi = np.percentile(img[img > 0] if (mode == "percentile_valid" and (img > 0).any()) else img, (1, 99))  # percentile_valid (default off): the nodata zeros of a full-field undistortion do not count in the stretch
    return np.clip((img.astype(np.float32) - lo) / max(float(hi - lo), 1.0) * 255.0, 0, 255).astype(np.uint8)


def homography_similarity(H, w, h):
    """(scale, rotation in degrees) of the local similarity part of H at the query centre (w / 2, h / 2): both images are north-up at the same gsd, so a true match is ~ (1, 0)."""
    H = np.asarray(H, np.float64)
    x, y = w / 2.0, h / 2.0
    d = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    J = np.array([[(H[0, 0] * d - (H[0, 0] * x + H[0, 1] * y + H[0, 2]) * H[2, 0]) / d ** 2, (H[0, 1] * d - (H[0, 0] * x + H[0, 1] * y + H[0, 2]) * H[2, 1]) / d ** 2],
                  [(H[1, 0] * d - (H[1, 0] * x + H[1, 1] * y + H[1, 2]) * H[2, 0]) / d ** 2, (H[1, 1] * d - (H[1, 0] * x + H[1, 1] * y + H[1, 2]) * H[2, 1]) / d ** 2]])
    return float(np.sqrt(abs(np.linalg.det(J)))), float(np.degrees(np.arctan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1])))


def geom_ok(H, w, h, gate, alt_m=None, relief_m=0.0, scale_check=True):
    """gate = None (off) or (scale_tol, rot_deg): the homography's scale within 1 +- tol and its rotation within +-rot_deg. tol = max(scale_tol, relief_m / alt_m): terrain relief of relief_m
    under a camera alt_m above the take-off ground changes the true scale by about that fraction. scale_check = False drops the scale test (the rotation test stays)."""
    if not gate:
        return True
    sc, rot = homography_similarity(H, w, h)
    tol = max(gate[0], relief_m / alt_m) if alt_m else gate[0]
    return (not scale_check or abs(sc - 1.0) <= tol) and abs(rot) <= gate[1]


def matching_gsd(cfg, height_agl_m, f_px):
    """The adaptive matching gsd (m/px): the native gsd (height / f) over adaptive_match_div, clipped to [crop_gsd, 8]. A query whose gsd rule says the 0.5 m working map is too coarse
    (native / adaptive_match_div < crop_gsd, low_gsd_fine on) uses low_alt_div / low_alt_floor instead (the native 0.3 m map); so do frames under low_alt_m (an altitude limit, 0 = off)."""
    div, floor = cfg["adaptive_match_div"], cfg["crop_gsd"]
    native = height_agl_m / f_px
    if height_agl_m < cfg["low_alt_m"] or (cfg.get("low_gsd_fine") and native / div < cfg["crop_gsd"]):
        div, floor = cfg["low_alt_div"], cfg["low_alt_floor"]
    cap = float(cfg.get("max_match_gsd") or 8.0)  # audit 19 Nov: the 8 m/px cap binds above ~2.4 km (fx 202), the query canvas then grows past 640 px and leaves the brute-force path; 16 keeps native / 1.5 up to 3.6 km
    base = float(np.clip(native / div, floor, cap))
    mult = float(cfg.get("_g_mult", 1.0))  # gsd_retry: applied AFTER the 8 m/px cap, so the retry is a real x mult at every height (it was clipped above 1.6 km and a no-op above 2.4 km); identical to the old value wherever base x mult <= 8
    return float(np.clip(base * mult, floor, cap * max(1.0, mult)))


def fit_canvas(qh, qw, base=(640, 480), mult=32):
    """cfg match_canvas = "fit" (default off, GitHub issue 7): the matching window (width, height) large enough to hold the whole rendered query instead of cropping it to 640 x 480;
    multiples of `mult`, never smaller than `base`. Needs the PyTorch backbone (the TensorRT plan has a fixed 640 x 480 input)."""
    up = lambda v: -(-int(v) // mult) * mult
    return max(base[0], up(qw)), max(base[1], up(qh))


def photometric(arr, name):
    """8-bit photometric look for a second pass: 'g<gamma>' (value^gamma), 'inv' (polarity), 'ginv<gamma>'; 0 stays 0 (nodata)."""
    x = np.arange(256) / 255.0
    if name.startswith("cl"):  # CLAHE (clip limit = the number, default 2.0, 8x8 tiles); 0 stays 0 and valid pixels stay >= 1
        out = cv2.createCLAHE(clipLimit=float(name[2:] or 2.0), tileGridSize=(8, 8)).apply(np.ascontiguousarray(arr))
        out = np.maximum(out, 1).astype(np.uint8)
        out[arr == 0] = 0
        return out
    if name.startswith("lcn"):  # [B] local contrast normalisation (sigma = the number, default 8 px), masked (0 = nodata stays 0, valid >= 1): out = 128 + 45 (x - mu) / (sd + 2)
        sg = float(name[3:] or 8.0); m = (arr > 0).astype(np.float32); xf = arr.astype(np.float32)
        den = cv2.GaussianBlur(m, (0, 0), sg) + 1e-6; mu = cv2.GaussianBlur(xf * m, (0, 0), sg) / den
        sd = np.sqrt(np.maximum(cv2.GaussianBlur(((xf - mu) ** 2) * m, (0, 0), sg) / den, 1e-3))
        out = np.clip(128 + 45 * (xf - mu) / (sd + 2.0), 1, 255).astype(np.uint8); out[arr == 0] = 0
        return out
    if name == "inv":
        lut = np.clip(256 - np.arange(256), 1, 255)
    elif name.startswith("ginv"):
        lut = np.clip(255 * (1 - x ** float(name[4:])) + 1, 1, 255)
    elif name.startswith("g"):
        lut = np.clip(255 * x ** float(name[1:]), 1, 255)
    else:
        raise ValueError(name)
    lut = lut.astype(np.uint8); lut[0] = 0
    return lut[arr]


def apply_look(gray, q, look):
    """look None | 'map:<f>' (the map crop) | 'qry:<f>' (the thermal query): returns (gray, q) for the matcher."""
    if not look:
        return gray, q
    side, f = look.split(":", 1)
    if side == "both":  # [B] the same representation on the map crop AND the query (modality-invariant look)
        return photometric(gray, f), photometric(q, f)
    return (photometric(gray, f), q) if side == "map" else (gray, photometric(q, f))



RING = [(int(round(r * np.cos(a))), int(round(r * np.sin(a)))) for r in (16, 24, 32) for a in np.arange(8) * np.pi / 4]


def verify_z(q, gray, H):
    """Photometric verification of a placement (cfg verify_accept; research probe V, tools/c_verify.py): the query warped into the crop with H, NCC of the 9 CFOG oriented-gradient
    channels over the eroded footprint at H (s0) and with the warped query shifted 16 / 24 / 32 px in 8 directions; z = (s0 - mean) / sd of those 24 = how peaked the placement is,
    independent of the matcher. NaN when the footprint is too small."""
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










def _translation_pos(engine, px, py, tile, shape, rec, qshape):
    """the engine's own position (rectified ray / camera foot) for a pure translation placement of the query's top-left corner at crop pixel (px, py)."""
    H = np.array([[1.0, 0, px], [0, 1.0, py], [0, 0, 1.0]])
    o = engine.result(dict(inl=0, res=dict(H=H, inliers=0, inlier_pts=[]), tile=tile, shape=shape, rank=0, stage="shadow", policy="corr"), rec, qshape, {}, final=False)
    return o["latitude"], o["longitude"], H


def _memlog(path, label):
    """cfg mem_report = a file path (default off): append one line with this process's RSS, its CUDA allocator (allocated / reserved / peak) and the GPU memory in use (whole device), at a named stage of start-up / the first frames."""
    if not path:
        return
    try:
        rss = int([ln for ln in open("/proc/self/status") if ln.startswith("VmRSS")][0].split()[1]) // 1024
        hwm = int([ln for ln in open("/proc/self/status") if ln.startswith("VmHWM")][0].split()[1]) // 1024
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            c = (torch.cuda.memory_allocated() >> 20, torch.cuda.memory_reserved() >> 20, torch.cuda.max_memory_allocated() >> 20, (total - free) >> 20)
        else:
            c = (0, 0, 0, 0)
        with open(path, "a") as f:
            f.write("%s\t%s\trss_MB=%d\trss_peak_MB=%d\tcuda_alloc_MB=%d\tcuda_reserved_MB=%d\tcuda_peak_alloc_MB=%d\tgpu_device_used_MB=%d\n" % (time.strftime("%H:%M:%S"), label, rss, hwm, *c))
    except Exception:
        pass


def _tilt_desc(img):
    """audit 20 Nov: polarity-invariant oriented-gradient descriptor (4 orientations, L2-normalised per pixel) for the tilt refinement (thermal vs pan)."""
    g = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    d = np.stack([cv2.GaussianBlur(np.abs(gx * math.cos(k * math.pi / 4) + gy * math.sin(k * math.pi / 4)), (0, 0), 1.5) for k in range(4)], -1)
    return (d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-3)).astype(np.float32)


def _refine_matches(qd, md, q, m, T=10, S=6):
    """audit 20 Nov: each coarse match refined: template (2T+1)^2 of the query descriptor around q, SSD over +-S px around m in the map descriptor, sub-pixel parabola. NaN where it cannot run."""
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
            qual[i] = float(np.median(c) / (c[y0, x0] + 1e-6))  # distinctiveness of the SSD minimum
    _refine_matches.quality = qual
    return out


def takeoff_elev_usable(te, check_m=None):
    """audit 19 Nov: may the DEM path use this take-off elevation? None / NaN = the column was missing; 0 = missing (legacy reading, the old parser wrote 0 for an empty
    column) unless the plausibility check (check_m, the DEM range test in _pass) is on to vet it: a coastal take-off really is at ~0 m."""
    try:
        v = float(te)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(v)) and (v != 0.0 or bool(check_m))


def fallback_scale(psr):
    """(picked, chosen) from {scale: PSR of the scan}: picked = the sharpest scale (ties go to the one nearest 1, a missing / NaN PSR ranks last); chosen = picked, or the runner-up if picked is 1.0
    (the given altitude, which the first pass has already tried). chosen is None for fewer than two scales."""
    ok = lambda v: v is not None and np.isfinite(v)
    ranked = sorted(psr, key=lambda s: (psr[s] if ok(psr[s]) else -1e9, -abs(s - 1.0)), reverse=True)
    if len(ranked) < 2:
        return (ranked[0] if ranked else None), None
    return ranked[0], (ranked[1] if ranked[0] == 1.0 else ranked[0])


class Engine:
    _hmult, _fp_m, _hnote, _pv = 1.0, None, {}, []  # audit 19 Nov: class defaults (FineChain bypasses __init__); _pass sets per-frame instance values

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
        _mem = self.cfg.get("mem_report")
        _memlog(_mem, "engine_init_start")
        self.me, self.mm, self.preprocess, self.wrrf = me, mm, preprocess, wrrf
        ref = Path(reference)
        self.whole_map = bool(self.cfg.get("whole_map", False))
        t0 = time.perf_counter()
        idx = nio.load_json(ref / "index" / "tiles.json")
        self.tid = idx["order"]
        self.T = pd.DataFrame([idx["tiles"][t] for t in self.tid])
        dm = self.cfg.get("desc_mmap_dir")  # cfg desc_mmap_dir: per-member .npy copies (scripts/build_mmap_index.py), memory-mapped; retrieval reads only the prior-disc rows
        if dm:
            self.tdesc = [np.load(os.path.join(dm, f"{k}.npy"), mmap_mode="r") for k in ("megaloc", "vlad11", "vlad8")]
        elif self.cfg.get("desc_mmap") and (ref / "index" / "desc_megaloc.npy").exists():  # cfg desc_mmap (default off): the tile descriptors as separate .npy files (tools/convert_index_mmap.py), memory-mapped
            self.tdesc = [np.load(ref / "index" / f"desc_{n}.npy", mmap_mode="r") for n in ("megaloc", "vlad11", "vlad8")]
        else:
            z = np.load(ref / "index" / "descriptors.npz")
            self.tdesc = [z["megaloc"], z["vlad11"], z["vlad8"]]
        _memlog(_mem, "descriptors_loaded")
        self.map = thermal.ThermalMap(str(ref), self.cfg.get("map_name", "changsha"))
        self.extra = []  # (embed fn, tile descriptors): cfg extra_desc = [model names], extra_desc_tiles = npz made by scripts/build_extra_desc.py
        if self.cfg.get("extra_desc"):
            from nadir import extra_desc as XD
            et = self.cfg.get("extra_desc_tiles")
            if dm:
                zt = {n: np.load(os.path.join(dm, f"{n}.npy"), mmap_mode="r") for n in self.cfg["extra_desc"]}
            elif et and os.path.isdir(et):  # a directory of <name>.npy files (memory-mapped; only the candidate rows are read)
                zt = {n: np.load(os.path.join(et, f"{n}.npy"), mmap_mode="r") for n in self.cfg["extra_desc"]}
            else:
                zt = np.load(et)
            self.extra = [(XD.build(n), zt[n]) for n in self.cfg["extra_desc"]]
        self.coarse = None
        if self.cfg.get("coarse_fallback"):  # default off: coarse-final as the last resort for a frame nothing else answers (nadir/coarse_fallback.py)
            from nadir.coarse_fallback import CoarseFallback
            self.coarse = CoarseFallback(ref, self.cfg["coarse_fallback"], self.cfg.get("map_name", "changsha"), float(self.cfg.get("prior_radius_m", 5000.0)))
            _memlog(_mem, "coarse_fallback_loaded")
        self._fine_source(ref)
        _memlog(_mem, "map_opened")
        self.embed = shared_vlad(BLOCKS, state=load_state(ref / "index" / "vlad_state.npz"))
        _memlog(_mem, "vlad_state_loaded")
        self.tmp = tempfile.mkdtemp(prefix="ir_engine_")
        self._ref, self._tl = str(ref), threading.local()
        self.pool = ThreadPoolExecutor(max_workers=int(self.cfg.get("crop_threads") or 3))  # crops are cut from ref.tif in the background while the GPU matches the previous candidates (cfg crop_threads, default 3)
        with deterministic_scope():
            self.embed([self._write_png(np.zeros((256, 256), np.uint8), "warm")], batch=1)  # loads MegaLoc once
            fc = self.cfg.get("feature_cache_dir")  # cfg feature_cache_dir: memory-mapped fp16 scorer channels (built on the first start if missing), see nadir.ir_scores
            fcp = (lambda k, g: os.path.join(fc, f"{k}_{g:g}m.npy")) if fc else (lambda k, g: None)
            if fc:
                os.makedirs(fc, exist_ok=True)
            sw = bool(self.cfg.get("scorer_window"))  # cfg scorer_window (default off): the scorers keep the 8-bit gray map and compute each query's prior-window features on the GPU (nadir/gpu_feats.py)
            sc = str(ref / "index" / "feat_stats_struct2.json")
            _memlog(_mem, "megaloc_loaded")
            self.scorers = dict(cfog4=GradientScorer("cfog", self.map, 4.0, self.T, self.whole_map, cache=fcp("cfog", 4.0), window=sw), cfog2=GradientScorer("cfog", self.map, 2.0, self.T, self.whole_map, cache=fcp("cfog", 2.0), window=sw),
                                struct2=GradientScorer("structural", self.map, 2.0, self.T, self.whole_map, cache=fcp("structural", 2.0), window=sw, stats_cache=sc))
        _memlog(_mem, "gradient_scorers_built")
        cwd = os.getcwd()
        self.match = mm.load_matcher(self.cfg.get("minima_repo") or os.environ.get("MINIMA_REPO") or str(Path.home() / "MINIMA"), "loftr", float(self.cfg.get("loftr_thr", 0.2)))  # loftr_thr: hif_fine_v1 benchmark copy
        os.chdir(cwd)
        _memlog(_mem, "matcher_loaded")
        if self.cfg["match_batch"] > 1 or self.cfg["cudnn_benchmark"] or self.cfg["compile"] or self.cfg.get("trt_backbone"):  # minima-speed options (scripts/match_minima.py FastMinima; it applies the fp16 autocast itself)
            self.match = mm.FastMinima(self.match, self.cfg["fp16"], self.cfg["match_batch"], self.cfg["cudnn_benchmark"], self.cfg["compile"], self.cfg.get("trt_backbone"))
        elif self.cfg["fp16"]:
            mm.autocast_fp16(self.match)
        mm.minima_pairs(self.match, np.zeros((me.EDM_H, me.EDM_W), np.uint8), np.zeros((me.EDM_H, me.EDM_W), np.uint8), "loftr")
        self.startup_s = time.perf_counter() - t0
        _memlog(_mem, "startup_done")
        self.last_candidate_s = 1.0
        self.last_crop_wait_s = self.last_crop_read_s = 0.0  # crop-aware budget (cfg crop_aware_budget / crop_guard): blocked-on-crop and crop-read seconds of the last candidate
        self._alt = None  # this frame's height_agl_m (the gate's relief tolerance)
        self.dem, self._dem_ctx = None, None  # cfg dem_height (default off): GLO-30 ground height per candidate tile
        self._hmult, self._fp_m, self._hnote = 1.0, None, {}  # audit 19 Nov: scale-fallback height factor (DEM path), query footprint (m), per-frame height notes for the debug
        if self.cfg.get("dem_height"):
            from nadir.dem_height import GroundHeight
            self.dem = GroundHeight(self.cfg.get("dem_dir") or (Path(ref) / "dem"))
        self._g, self._rg = None, 1.0  # this frame's matching / retrieval gsd under scale = "adaptive" (None: the fixed crop_gsd / 1 m)

    # ------------------------------------------------------------------ helpers
    def gate_ok(self, H, w, h, inliers=None, alt=None):
        """geom_ok with this run's settings: geom_gate, gate_relief_m (terrain relief, widens the scale tolerance to relief / altitude) and gate_scale_check (False = no scale test); the altitude is the frame's."""
        gate = self.cfg.get("geom_gate")
        ro = self.cfg.get("rot_override")  # [min_inliers, max_rot_deg] (default off): a very strong match (>= min_inliers) may be rotated up to max_rot_deg (a yaw metadata error of ~20 deg rejected a 260-inlier true match, ir_0545)
        if ro and gate and inliers is not None and inliers >= ro[0]:
            gate = (gate[0], max(gate[1], ro[1]))
        return geom_ok(H, w, h, gate, self._alt if alt is None else alt, self.cfg.get("gate_relief_m", 0.0), self.cfg.get("gate_scale_check", True))

    def _fine_source(self, ref):
        """fine_map_src "auto" (the default): the finer crops (matching gsd below crop_gsd) are read from the satellite tif that built the reference map, found in its ref.tif.json sidecar
        (src, lo, hi: the common stretch of the working copy), so no finer copy is kept on disk. Without a sidecar (or a fine_map_root) there is no finer map and the low-altitude rule is switched off."""
        if self.cfg.get("fine_map_src") == "auto":
            self.cfg["fine_map_src"] = None
            side = Path(ref) / "reference_map" / self.cfg.get("map_name", "changsha") / "ref.tif.json"
            if side.exists() and not self.cfg.get("fine_map_root"):
                j = json.loads(side.read_text())
                if not Path(j["src"]).exists() and j.get("src_rel") and (side.parent / j["src_rel"]).exists():
                    j["src"] = str((side.parent / j["src_rel"]).resolve())      # built elsewhere (PARAM): the raw map relative to the sidecar
                if not Path(j["src"]).exists() and not self.cfg.get("fine_map_optional"):  # fail loudly: without the native scene the low-altitude rule would be switched off for every frame under ~150 m and the scores would silently drop
                    raise RuntimeError(f"fine map source missing: {j['src']} (named in {side}). Restore it, repoint the sidecar, or set cfg fine_map_optional = true to run without the finer crops (the low-altitude rule is then switched off).")
                if Path(j["src"]).exists():
                    if j.get("render"):
                        self.cfg["fine_map_src"], self.cfg["fine_map_limits"] = j["src"], [j["lo"], j["hi"]]
                        self.cfg["fine_map_bands"], self.cfg["fine_map_render"] = j["bands"], j["render"]
                    elif j.get("per_band"):
                        self.cfg["fine_map_src"], self.cfg["fine_map_limits"] = j["src"], [[l[0] for l in j["limits"]], [l[1] for l in j["limits"]]]
                        self.cfg["fine_map_bands"] = j["bands"]
                    else:
                        self.cfg["fine_map_src"], self.cfg["fine_map_limits"] = j["src"], [j["lo"], j["hi"]]
        if not (self.cfg.get("fine_map_src") or self.cfg.get("fine_map_root")):
            self.cfg["low_alt_m"], self.cfg["low_gsd_fine"] = 0.0, False

    def _write_png(self, img, name):
        p = os.path.join(self.tmp, f"{name}.png")
        cv2.imwrite(p, img)
        return p

    def _map(self, fine=False):
        """a ThermalMap per thread (each owns its file handle); fine = the finer copy of cfg fine_map_root (matching gsd below crop_gsd), else the reference map."""
        if fine:
            if not hasattr(self._tl, "fmap"):
                if self.cfg.get("fine_map_src"):  # windowed reads of the original satellite tif, stretched on the fly (no 0.3 m copy on disk)
                    self._tl.fmap = thermal.StretchedSatMap(self.cfg["fine_map_src"], *self.cfg["fine_map_limits"], bands=self.cfg.get("fine_map_bands"), render=self.cfg.get("fine_map_render"))
                else:
                    self._tl.fmap = thermal.ThermalMap(self.cfg["fine_map_root"], self.cfg.get("map_name", "changsha"))
            return self._tl.fmap
        if threading.current_thread() is threading.main_thread():
            return self.map
        if not hasattr(self._tl, "map"):
            self._tl.map = thermal.ThermalMap(self._ref, self.cfg.get("map_name", "changsha"))
        return self._tl.map

    def _tile_h(self, lat, lon, footprint=False):
        """cfg dem_height: the height above ground at a candidate's centre (None when the feature is off).
        footprint=True with cfg dem_footprint_mean (audit 19 Nov, default off): the MEAN height above ground over the query footprint around the point (5 x 5 DEM samples over
        +-0.4 footprint) instead of one sample: on real hilly ground (GLO-30, Western Ghats) one sample is > 10 % off on 3.7 % of 1 km frames, the footprint mean on 1.0 %.
        The result carries the scale-fallback factor _hmult (1 outside a fallback retry)."""
        if self.dem is None or self._dem_ctx is None:
            return None
        h_take, elev, _ = self._dem_ctx
        mf = float(self.cfg.get("dem_min_frac") or 0.25)
        h = None
        if footprint and self.cfg.get("dem_footprint_mean") and self._fp_m:
            hs = []
            for dn in np.linspace(-0.4, 0.4, 5):
                for de in np.linspace(-0.4, 0.4, 5):
                    la, lo = offset_latlon(lat, lon, de * self._fp_m, dn * self._fp_m)
                    g = self.dem.ground(la, lo)
                    if g is not None:
                        hs.append(h_take + elev - g)
            if len(hs) >= 13:
                h = max(mf * h_take, float(np.mean(hs)))
        if h is None:
            gate = self.cfg.get("dem_gate_m")
            if gate:  # 21 Nov (default off): GLO-30 is a SURFACE model (buildings, canopy); a ground-vs-take-off difference under the gate is treated as flat (plain height above take-off).
                g_ = self.dem.ground(lat, lon)  # Gate fixed a priori at 20 m (~3 x bare-terrain error 4 m LE90 + building / canopy 5-15 m); real relief (hills) above it still corrects.
                if g_ is None or abs(g_ - elev) < float(gate):
                    return h_take * self._hmult
            h = self.dem.height_above_ground(lat, lon, h_take, elev, mf)
        mc = self.cfg.get("dem_min_change")
        if mc:      # dem_min_change: a correction too small to matter only re-renders the query; keep the metadata height
            from nadirx.dem import gate_height
            h = gate_height(h, h_take, mc)
        return h * self._hmult

    def _tile_alt(self, ti):
        t = self.T.iloc[ti]
        return self._tile_h((t.lat_min + t.lat_max) / 2, (t.lon_min + t.lon_max) / 2)

    def crop(self, tile_idx, g=None, q_m=None):
        return self._crop_at(*self._crop_geometry(tile_idx, g, q_m))

    def _crop_geometry(self, tile_idx, g, q_m):
        """(gray crop as the matcher reads it, tile dict of its bounds): the 600 m square around the tile centre at 0.5 m/px, as scripts/build_ir_crops.py cuts it.
        crop_rule "tile_footprint" (needs q_m = the long side of the north-up query in metres): never larger than tile side + q_m x crop_margin, the smallest square that contains the whole
        query footprint for every query centre inside the tile (geometry only, no tuned size)."""
        t = self.T.iloc[tile_idx]
        lat, lon = (t.lat_min + t.lat_max) / 2, (t.lon_min + t.lon_max) / 2
        size, gsd = self.cfg["crop_m"], self.cfg["crop_gsd"]
        hc = self._tile_h(lat, lon, footprint=True) if g is not None else None
        if hc is not None:  # dem_height: the query was rendered for the frame's nominal height_agl_m; at this candidate the ground is at another height, so the same query pixel covers x h_c / height_agl_m metres: cut this candidate's map at that gsd
            r = hc / self._dem_ctx[2]
            g = g * r
            q_m = q_m * r if q_m else q_m
        if g is not None:  # adaptive scale: the same crop in pixels (crop_m / crop_gsd) at the query's matching gsd
            size, gsd = max(self.cfg["crop_m"] / self.cfg["crop_gsd"] * g, self.cfg["crop_m"]), g  # the same pixels; a gsd below crop_gsd keeps crop_m metres (more pixels)
        if self.cfg.get("crop_rule") == "tile_footprint" and q_m:
            tile_m = (t.lat_max - t.lat_min) * 111320.0
            size = min(size, tile_m + q_m * self.cfg.get("crop_margin", 1.0))
        return lat, lon, size, gsd

    def _crop_at(self, lat, lon, size, gsd):
        _t_read0 = time.perf_counter()  # crop timing (logged per candidate as cr)
        rgb = self._map(fine=bool(self.cfg.get("fine_map_root") or self.cfg.get("fine_map_src")) and gsd < max(self.cfg["crop_gsd"], self.cfg.get("fine_map_max_gsd") or 0.0)).crop(lat, lon, size, size, gsd)  # fine_map_max_gsd (default off): also read crops up to this matching gsd from the native satellite tif instead of the working copy
        la0, lo0 = offset_latlon(lat, lon, -size / 2, -size / 2)
        la1, lo1 = offset_latlon(lat, lon, size / 2, size / 2)
        gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.uint8)
        if self.cfg.get("map_stretch"):  # cfg map_stretch = [lo_pct, hi_pct] (default off): per-crop percentile stretch of the MAP crop to 1..255 (the thermal side is stretched 1-99 per frame); nodata stays 0
            v = gray[gray > 0]
            if v.size > 100:
                lo_, hi_ = np.percentile(v, self.cfg["map_stretch"])
                gray = np.where(gray > 0, np.clip((gray.astype(np.float32) - lo_) / max(hi_ - lo_, 1.0) * 254 + 1, 1, 255), 0).astype(np.uint8)
        if self.cfg.get("map_blur"):  # cfg map_blur = sigma in MATCHING pixels (= query pixels at this scale; default off): Gaussian blur of the MAP crop only, tied to the query gsd by construction; nodata stays 0
            m_ = gray > 0
            gray = np.where(m_, cv2.GaussianBlur(gray, (0, 0), float(self.cfg["map_blur"])), 0).astype(np.uint8)
            gray[m_ & (gray == 0)] = 1
        if self.cfg.get("map_unsharp"):  # cfg map_unsharp = [sigma_px, amount] (default off): unsharp mask of the MAP crop only, sigma in matching pixels (tied to the query gsd), nodata stays 0
            us = self.cfg["map_unsharp"]
            m_ = gray > 0
            g32 = gray.astype(np.float32)
            sharp = g32 + float(us[1]) * (g32 - cv2.GaussianBlur(g32, (0, 0), float(us[0])))
            gray = np.where(m_, np.clip(sharp, 1, 255), 0).astype(np.uint8)
        if self.cfg.get("map_lcn"):  # cfg map_lcn = sigma in px (default off): local contrast normalisation of the MAP crop only (the query is untouched), masked, nodata stays 0
            gray = photometric(gray, "lcn%g" % float(self.cfg["map_lcn"]))
        return gray, dict(lat_min=float(la0), lat_max=float(la1), lon_min=float(lo0), lon_max=float(lo1), _t_read=round(time.perf_counter() - _t_read0, 4))

    def _h_eff(self, rec):
        """The height the pixel-to-ground scale is computed from (default off = height_agl_m): k * (height_agl_m - e), k = cfg gsd_scale (a camera constant: the true native gsd as a multiple of height / f), e = cfg ground_offset_m
        (the ground above the height reference, metres). Regime thresholds (low_alt_m ...) keep using height_agl_m."""
        return float(rec["height_agl_m"] - float(self.cfg.get("ground_offset_m") or 0.0)) * float(self.cfg.get("gsd_scale") or 1.0)

    def query_images(self, rec):
        """(north-up 1 m/px query for the retrieval, north-up query at crop_gsd m/px for the matching) from the native image: scale from the native intrinsics and height_agl_m,
        rotation by the image-up azimuth (body yaw + 180 in the PS mount convention)."""
        native = read_native(rec["image"], self.cfg.get("input_16bit", "percentile"))
        if native is None:
            raise ValueError("unreadable image")
        cam = rec["camera"]
        fov = 2 * np.degrees(np.arctan(cam["width"] / 2 / cam["f_px"]))
        self._g, self._rg = None, 1.0
        self._src, self._rsrc = None, None  # the frame for the scale-fallback scan: nadir (native, heading, fov) | rectified (native, convention)
        mode = self.cfg.get("oblique")
        if mode:  # Thermal-Oblique (nadir/oblique.py): the CSV yaw is the image-up azimuth already
            conv = OB.Convention(self.cfg.get("oblique_yaw_offset", 0.0), self.cfg.get("oblique_depression", "abs_pitch"), self.cfg.get("oblique_convention", "gimbal"))
            if mode == "a":  # unchanged pipeline: the nadir assumption
                heading = (rec["attitude_deg"]["yaw"] + conv.yaw_offset_deg) % 360.0
                return tuple(self.preprocess(native, rec["height_agl_m"], heading, g, fov) for g in (1.0, self.cfg["crop_gsd"]))
            plan = ((1.0, (240, 320)), (self.cfg["crop_gsd"], (480, 640)))
            if conv.kind == "ps" and self.cfg.get("scale") == "adaptive":  # the nadir path's scales and footprint-sized windows (the fixed 320 x 240 m windows suit a 1280 x 1024 camera at 200-330 m only)
                native_gsd = rec["height_agl_m"] / cam["f_px"]
                self._g = matching_gsd(self.cfg, rec["height_agl_m"], cam["f_px"])
                self._rg = float(np.clip(native_gsd, 1.0, 8.0))
                plan = tuple((g, uav_position.Preprocess((cam["width"], cam["height"]), self._h_eff(rec), (rec["attitude_deg"]["yaw"] + 180.0) % 360.0, g, fov).shape) for g in (self._rg, self._g))
                self._rsrc = (native, conv)  # the scan renders the rectified window at other altitudes
            rec_s = dict(rec, height_agl_m=self._h_eff(rec)) if (self.cfg.get("gsd_scale") or self.cfg.get("ground_offset_m")) else rec  # default off: the corrected height drives the pixel scale of the rectified query (the default oblique path); the position still uses the recorded height
            r1, r05 = (OB.Rectified(native, rec_s, conv, g, shape) for g, shape in plan)
            self._rq = r05  # the window the matching sees: its pixel maps give the positions
            return r1.image, r05.image
        heading = (rec["attitude_deg"]["yaw"] + 180.0) % 360.0
        if self.cfg.get("scale") == "adaptive":  # the matching gsd follows the query's native ground sampling (crop_gsd up to 8 m), the retrieval gsd = max(1, native)
            native_gsd = rec["height_agl_m"] / cam["f_px"]
            self._g = matching_gsd(self.cfg, rec["height_agl_m"], cam["f_px"])
            self._rg = float(np.clip(native_gsd, 1.0, 8.0))
            self._src = (native, heading, fov)
            return tuple(self.preprocess(native, self._h_eff(rec), heading, g, fov) for g in (self._rg, self._g))  # default off: only the resampling factor changes, the output grids (and the regime thresholds) keep their gsd
        return tuple(self.preprocess(native, rec["height_agl_m"], heading, g, fov) for g in (1.0, self.cfg["crop_gsd"]))

    def retrieve_whole_frame(self, q1, rec):
        """cfg whole_frame_above_m (default off, experiment H4): for a frame at or above that height skip the tile retrieval and register the whole north-up frame by correlation. The CFOG 4 m
        features of the map (pooled by min(coarse_corr, query gsd // 4 m)) are correlated with the frame at its own gsd over the 5 km prior circle; the top non-max-suppressed peaks (radius = half the
        frame) become the candidate tiles (the tile whose centre is nearest to a peak), in peak order, at most 20. Returns (tile indices, peak values) like retrieve. Port of exp/overnight-1030 676daa5
        (nadir/exp_h4_engine.py), built on the corr_scan window / peaks of the scale scan."""
        from corr_scan import peaks, window
        import cfog_rank as cr
        sc = self.scorers["cfog4"]
        prior = (rec["prior_lat"], rec["prior_lon"])
        assert abs(self.cfg.get("prior_radius_m", 5000.0) - 5000.0) < 1e-6, "corr_scan.window / peaks use the 5 km prior circle"
        f = int(min(self.cfg["coarse_corr"], max(1, self._rg // sc.gsd)))
        try:
            with deterministic_scope():
                qf, mask = sc.query_feat(cv2.cvtColor(q1, cv2.COLOR_GRAY2BGR), self._rg, sc.gsd * f)
                h, w = mask.shape
                Fm, Fsq, shape, ya, xa, Hp, Wp = window(sc, prior, h, w, f)
                ncc = cr.masked_ncc(Fm, Fsq, shape, qf, mask, Hp, Wp)
                del Fm, Fsq
                pk, _ = peaks(ncc, sc, prior, ya, xa, h, w, f, k=40)
                del ncc
        finally:
            if hasattr(sc.f, "release"):
                sc.f.release()
        T = self.T
        mlat, mlon = meters_per_deg((sc.b["lat_min"] + sc.b["lat_max"]) / 2)
        clat, clon = (T.lat_min.values + T.lat_max.values) / 2, (T.lon_min.values + T.lon_max.values) / 2
        cand, scores, seen = [], [], set()
        for v, lat, lon in pk:
            ti = int(np.argmin((clat - lat) ** 2 * mlat ** 2 + (clon - lon) ** 2 * mlon ** 2))
            if ti not in seen:
                seen.add(ti); cand.append(ti); scores.append(float(v))
            if len(cand) >= 20:
                break
        return np.array(cand), np.array(scores)

    def retrieve(self, q1, rec):
        """G flat top-20 tile indices (into self.T) and their scores, from the north-up 1 m/px query."""
        wf = self.cfg.get("whole_frame_above_m")
        if wf is not None and rec["height_agl_m"] >= wf and rec.get("prior_lat") is not None and not self.whole_map:
            return self.retrieve_whole_frame(q1, rec)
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
        desc = sum(z(np.asarray(t[cand], np.float32) @ x[0]) for t, x in zip(self.tdesc, qd))  # asarray: a memory-mapped (fp16) member reads only these rows
        for f, td in self.extra:  # extra global descriptors (BoQ ...): the same z-scored similarity term, equal weight
            desc = desc + z(np.asarray(td[cand], np.float32) @ f([qc])[0])
        parts = [(2, desc), (1, s2[cand]), (1, s4[cand]), (1, ss[cand])]
        if self.cfg.get("vtok_grid"):  # DINOv2 value-token search over a continuous map grid (scripts/vtok.py), default off
            if getattr(self, "_vt", None) is None:
                import vtok as VT
                _memlog(self.cfg.get("mem_report"), "before_value_token_grid")
                self._vt = VT.VTok(self.cfg["vtok_grid"], mmap=bool(self.cfg.get("vtok_mmap")))
                _memlog(self.cfg.get("mem_report"), "value_token_grid_loaded")
            q05 = self._q05
            tl, tn = ((T.lat_min.values + T.lat_max.values) / 2)[cand], ((T.lon_min.values + T.lon_max.values) / 2)[cand]
            mask = cv2.erode((q05 > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            ts, _, _ = self._vt.scores(q05, mask, float(self._g or self.cfg["crop_gsd"]), tl, tn, 128.0 / self._vt.s, win=((prior[0], prior[1], float(self.cfg.get("prior_radius_m", 5000.0)) + 300.0) if (self.cfg.get("vtok_window") and prior is not None) else None))  # vtok_window (default off): search only the window around the prior
            ts = np.where(ts < -1e8, np.nanmin(ts[ts > -1e8]) if (ts > -1e8).any() else 0.0, ts)
            parts.append((float(self.cfg.get("vtok_weight", 2)), z(ts)))
        sc = self.wrrf(parts, 60)
        order = np.argsort(-sc)
        if self.cfg.get("hard_negative_gt"):  # evaluation only (default off): the tiles holding the true position are removed from the candidates, so any accepted answer is a false accept
            if not hasattr(self, "_hn_gt"):
                self._hn_gt = json.load(open(self.cfg["hard_negative_gt"]))
            g = self._hn_gt[rec["name"]]
            glat, glon = g.get("gt_lat", g.get("lat")), g.get("gt_lon", g.get("lon"))
            hold = dist_to_bounds_m(glat, glon, T.lat_min.values[cand], T.lat_max.values[cand], T.lon_min.values[cand], T.lon_max.values[cand]) <= 0.0
            order = order[~hold[order]]
        o = order[:int(self.cfg.get("retrieve_n") or self.cfg.get("retrieval_depth") or 20)]  # cfg retrieve_n (best-ship) or retrieval_depth (research-arch): length of the candidate list
        return cand[o], sc[o]

    def _match_feats(self, res, qshape):
        """cfg log_match_feats (default off, logging only): extra accept signals of one candidate for offline analysis: raw = matches inside both images before RANSAC (inliers / inlier_ratio), ratio = inlier share,
        spread = convex-hull area of the inlier points over the query area, sx / sy = their spread (std / image side), resid = median reprojection residual (px), conf = mean match confidence."""
        if not self.cfg.get("log_match_feats") or res.get("H") is None:
            return {}
        try:
            pts = np.asarray(res.get("inlier_pts", []), np.float64).reshape(-1, 4)
            n = len(pts)
            out = dict(ratio=round(float(res.get("inlier_ratio", 0.0)), 3), raw=int(round(res["inliers"] / max(float(res.get("inlier_ratio", 0.0)), 1e-6))))
            if n >= 3:
                hull = cv2.convexHull(pts[:, :2].astype(np.float32))
                out.update(spread=round(float(cv2.contourArea(hull)) / (qshape[0] * qshape[1]), 4), sx=round(float(pts[:, 0].std() / qshape[1]), 4), sy=round(float(pts[:, 1].std() / qshape[0]), 4))
                H = np.asarray(res["H"], np.float64)
                pr = cv2.perspectiveTransform(pts[:, :2].reshape(-1, 1, 2), H).reshape(-1, 2)
                out["resid"] = round(float(np.median(np.hypot(*(pr - pts[:, 2:]).T))), 3)
            if res.get("mconf_mean") is not None:
                out["conf"] = round(float(res["mconf_mean"]), 3)
            if self.cfg.get("log_inlier_pts"):  # default off: the inlier pairs (query x, y, map x, y; canvas pixels) for the radial-scale analysis
                out["pts"] = [[round(float(v), 1) for v in p] for p in pts[:200]]
                out["qshape"] = [int(qshape[0]), int(qshape[1])]
            return out
        except Exception:
            return {}

    def thr_of(self, rank, stage_name):
        """Inlier threshold of a candidate: accept_thr in the top-5 stage, fallback_accept_thr in the fallback stage, centre_accept_thr (default: the fallback one) in the centre stage."""
        da = self.cfg.get("deep_accept")  # [min_rank, thr] (default off): candidates at rank >= min_rank need at least thr inliers (a stricter bar for deep fallback ranks)
        if rank <= self.cfg["topk"] and stage_name in ("top5", "regsd", "dense"):
            t = self.cfg["accept_thr"]
        elif stage_name == "centre" and self.cfg.get("centre_accept_thr") is not None:
            t = self.cfg["centre_accept_thr"]
        else:
            t = self.cfg["fallback_accept_thr"]
        lo = os.environ.get("NADIR_LOWALT_THR")   # round 11 (default off): "factor:below_m" - frames below below_m metres use thresholds x factor (factor from low-altitude impostors, not d1)
        if lo and self._alt is not None and float(self._alt) < float(lo.split(":")[1]):
            t = int(round(t * float(lo.split(":")[0])))
        return max(t, da[1]) if da and rank >= da[0] else t

    # ------------------------------------------------------------------ one image
    def infer(self, query, remaining, emit):
        """A CUDA out-of-memory error inside a frame ends that frame as a logged no_match (debug.oom = True) and the run continues; it is never an engine error (which restarts the worker)."""
        self._em = {"conf": None}  # cfg revoke_weak: the last emitted proposal's inliers

        def emit2(v):
            if isinstance(v, dict) and v.get("status") == "matched":
                self._em["conf"] = float(v.get("confidence") or 0)
            emit(v)
        try:
            return self._infer(query, remaining, emit2)
        except torch.cuda.OutOfMemoryError as e:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            return dict(status="no_match", debug=dict(oom=True, oom_msg=str(e)[:200], stage_reached="oom"))

    def _infer(self, query, remaining, emit):
        """The pipeline at the given altitude (_pass). With scale_fallback_scan (default off) a frame that ends as no_match gets one more pass at the altitude scale the correlation scan picked (fallback)."""
        t0 = time.perf_counter()
        out = self._pass(query, remaining, emit)
        if out.get("status") != "no_match" or not self.cfg.get("scale_fallback_scan"):
            return out
        return self.fallback(query, remaining, emit, out, time.perf_counter() - t0)

    def fallback(self, rec, remaining, emit, first, first_s):
        """scale_fallback_scan: the first pass found no match, so the altitude may be wrong. Scan the factors scale_fallback_scales (0.85 / 1.0 / 1.15) of the given altitude over the prior circle (PSR), take the
        sharpest (the runner-up if that is 1.0, already tried) and run the whole pipeline again with the altitude rescaled by it; same accept thresholds, the one deadline (nothing starts, before the scan or
        after it, with fewer than scale_fallback_min_s = 12 s left). A retry that does not match leaves the first pass's no_match (and its revoke flag) as the answer. debug.fallback logs this frame,
        debug.fallback.counts how often the stage fired / rescued and the scales picked so far (this worker)."""
        st = self.__dict__.setdefault("_fb_counts", dict(frames=0, retried=0, rescued=0, scales={}))
        st["frames"] += 1
        fb = dict(retried=False, first_pass_s=round(first_s, 3))
        out = first
        prior = (rec["prior_lat"], rec["prior_lon"]) if not self.whole_map and rec.get("prior_lat") is not None else None
        if prior is None or (self._src is None and self._rsrc is None):
            fb["skipped"] = "no prior" if prior is None else "no frame source"
        elif remaining() < self.cfg["scale_fallback_min_s"]:
            fb["skipped"] = "no time"
        else:
            try:
                t0 = time.perf_counter()
                res = self.scan(rec, prior, [float(x) for x in self.cfg["scale_fallback_scales"]], k=1)
                torch.cuda.empty_cache()
                psr = {s: r[1] for s, r in res.items()}
                picked, chosen = fallback_scale(psr)
                fb.update(scan_s=round(time.perf_counter() - t0, 3), psr={str(s): (round(v, 2) if v is not None and np.isfinite(v) else None) for s, v in psr.items()}, picked=picked, scale=chosen)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:  # the research stage must never cost the frame its (no_match) row
                chosen = None
                fb["skipped"] = "scan error: " + type(exc).__name__
            if chosen is None:
                fb.setdefault("skipped", "no scale")
            elif remaining() < self.cfg["scale_fallback_min_s"]:
                fb["skipped"] = "no time after scan"
            else:
                fb["retried"] = True
                st["retried"] += 1
                st["scales"][str(chosen)] = st["scales"].get(str(chosen), 0) + 1
                self._hmult = float(chosen) if self._dem_ctx is not None else 1.0  # audit 19 Nov: with the DEM on, the per-candidate height must carry the factor too (else the crop scale cancels it)
                try:
                    retry = self._pass(dict(rec, height_agl_m=rec["height_agl_m"] * chosen), remaining, emit)
                finally:
                    self._hmult = 1.0
                if retry.get("status") == "matched":
                    out = retry
                    st["rescued"] += 1
        fb["result"] = out["status"]
        fb["counts"] = dict(st, scales=dict(st["scales"]))
        out["debug"] = dict(out.get("debug") or {}, fallback=fb)
        return out

    def scan_render(self, rec):
        """render(height, gsd) -> the north-up grey query at that altitude and gsd, for the scan: the nadir preprocess, or on the rectified path (ps convention) the rectified window with the same footprint-sized shape."""
        cam = rec["camera"]
        fov = 2 * np.degrees(np.arctan(cam["width"] / 2 / cam["f_px"]))
        if self._src is not None:
            native, heading, fov = self._src
            return lambda h, rg: self.preprocess(native, h, heading, rg, fov)
        native, conv = self._rsrc
        yaw = (rec["attitude_deg"]["yaw"] + 180.0) % 360.0
        return lambda h, rg: OB.Rectified(native, dict(rec, height_agl_m=h), conv, rg, uav_position.Preprocess((cam["width"], cam["height"]), h, yaw, rg, fov).shape).image

    def scan(self, rec, prior, scales, k=5):
        """The correlation scan: the frame is rendered at each factor of the given altitude and correlated (masked NCC of CFOG 2 m features, pooled like coarse_corr for large footprints) over the
        5 km prior circle, sharing one map window. Returns {factor: (top-k non-max-suppressed peaks [(value, lat, lon)], peak-to-sidelobe ratio)}. (From branch corr-search / port-corr-check.)"""
        from corr_scan import peaks, window
        import cfog_rank as cr
        sc = self.scorers["cfog2"]
        cam = rec["camera"]
        render = self.scan_render(rec)
        f = int(min(self.cfg["coarse_corr"], max(1, self._rg // sc.gsd)))
        radius = self.cfg.get("prior_radius_m", 5000.0)
        assert abs(radius - 5000.0) < 1e-6, "corr_scan.window / peaks use the 5 km prior circle"
        try:
            with deterministic_scope():
                feats = {}
                for s in scales:
                    h = rec["height_agl_m"] * s
                    rg = float(np.clip(h / cam["f_px"], 1.0, 8.0))
                    q = render(h, rg)
                    feats[s] = sc.query_feat(cv2.cvtColor(q, cv2.COLOR_GRAY2BGR), rg, sc.gsd * f)
                hm, wm = max(m.shape[0] for _, m in feats.values()), max(m.shape[1] for _, m in feats.values())
                Fm, Fsq, shape, ya, xa, Hp, Wp = window(sc, prior, hm, wm, f)
                res = {}
                for s in scales:
                    qf, mask = feats[s]
                    ncc = cr.masked_ncc(Fm, Fsq, shape, qf, mask, Hp, Wp)
                    res[s] = peaks(ncc, sc, prior, ya, xa, mask.shape[0], mask.shape[1], f, k=k)
                    del ncc
                del Fm, Fsq, feats
        finally:
            if hasattr(sc.f, "release"):  # scorer_window: drop the cached feature window
                sc.f.release()
        return res

    def _frame_prefix(self, rec):
        """The per-frame state _pass sets before the query images (height, adapter switch, DEM context, notes). Its own method so nadirx/fine.py
        early fine (pipeline cfg early_fine, default off) can set the same state from its thread while the coarse stage still runs."""
        self._alt = rec["height_agl_m"]
        _ma = os.environ.get("NADIR_ADAPTER_MAX_ALT")   # 25 Nov height switch (default off): the swap adapter is bypassed (= the frozen base, s250) at and above this altitude
        if _ma:
            import swap_bb as _sb
            _sb.BYPASS = float(rec["height_agl_m"]) >= float(_ma)
            print("ADAPTER_BYPASS", int(_sb.BYPASS), rec.get("name"), file=sys.stderr, flush=True)
        # audit 19 Nov: no take-off elevation (optional column) -> no DEM per candidate
        te_ok = takeoff_elev_usable(rec.get("takeoff_elev_m"), self.cfg.get("takeoff_elev_check_m"))
        self._dem_ctx = None if (self.dem is None or not te_ok) else (float(rec.get("height_takeoff_m", rec["height_agl_m"])), float(rec["takeoff_elev_m"]) if rec.get("takeoff_elev_m") is not None else float(self.cfg.get("takeoff_elev_m") or 0.0), float(rec["height_agl_m"]))
        try:
            self._fp_m = float(rec["height_agl_m"]) * float(rec["camera"]["width"]) / float(rec["camera"]["f_px"])
        except Exception:
            self._fp_m = None
        self._pv = []  # audit 20 Nov: near misses for pose_verify (this pass)
        if self._hmult == 1.0:  # not inside a fallback retry (the retry keeps the first pass's notes)
            self._hnote = dict(takeoff_elev=("missing" if self.dem is not None and self._dem_ctx is None else None))
            self._tilt_memo = []  # 3 Dec: the per-frame tilt memo starts empty every frame
        if self._hmult != 1.0 and self._hnote.get("takeoff_elev") == "implausible":  # a fallback retry keeps the first pass's verdict
            self._dem_ctx = None
        chk = self.cfg.get("takeoff_elev_check_m")
        if chk and self._dem_ctx is not None and rec.get("prior_lat") is not None and self._hmult == 1.0:  # audit 19 Nov (default off): a take-off elevation outside the DEM's range within 15 km of the prior (+- chk m) is not credible: treat it as missing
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
        def emit(v):  # [B] cfg revoke_weak (default None = off): remember the last emitted proposal's confidence (inliers)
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
        self._q05 = q05  # the matching-scale query, read by the value-token retrieval member (default off)
        ov = self.cfg.get("retrieval_override")  # research only: {name: [tile ids]} replaces the retrieval top-20 (an upper-bound / what-if study, not a deployable path)
        if ov:
            if not hasattr(self, "_ov"):
                self._ov, self._tix = json.load(open(ov)), {t: i for i, t in enumerate(self.tid)}
            top = np.array([self._tix[t] for t in self._ov[rec["name"]]])
        else:
            top, _rs = self.retrieve(q1, rec)
            if self.cfg.get("log_match_feats"):  # logging only (default off)
                dbg["retrieval_scores"] = [round(float(x), 4) for x in np.asarray(_rs)[:50]]
        if (self.cfg.get("slow_factor") or 1) > 1:  # research only (see candidate())
            time.sleep((self.cfg["slow_factor"] - 1) * (time.perf_counter() - t0))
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
        coarse_pre = None  # coarse-final run early (config coarse_fallback.early_below_m): the frame's answer is still only used if it ends unanswered after the matching stages, at z >= z_min
        if self.coarse is not None and self.coarse.early_below_m is not None and rec["height_agl_m"] < self.coarse.early_below_m and remaining() > self.coarse.min_remaining:
            t0c = time.perf_counter()
            try:
                coarse_pre = self.coarse.locate(rec)
            except Exception as exc:
                coarse_pre = dict(z=None, error=type(exc).__name__)
            dbg["stages"]["coarse_early"] = round(time.perf_counter() - t0c, 3)
            inj = self.cfg["coarse_fallback"].get("inject") if isinstance(self.cfg.get("coarse_fallback"), dict) else None
            if inj and coarse_pre.get("lat") is not None and (coarse_pre.get("z") or 0.0) >= float(self.cfg["coarse_fallback"].get("inject_z_min", 0.0)):  # option G (cfg coarse_fallback.inject, default off): the coarse-final peak's tile becomes LoFTR candidate rank 1 (verified like any other; one shared coarse computation)
                clat = (self.T.lat_min.values + self.T.lat_max.values) / 2
                clon = (self.T.lon_min.values + self.T.lon_max.values) / 2
                d2 = ((clat - coarse_pre["lat"]) * 111320.0) ** 2 + ((clon - coarse_pre["lon"]) * 111320.0 * np.cos(np.radians(coarse_pre["lat"]))) ** 2
                inj_tiles = []
                for pla, plo in (coarse_pre.get("peaks") or [(coarse_pre["lat"], coarse_pre["lon"])])[:int(self.cfg["coarse_fallback"].get("inject_n", 1))]:
                    d2p = ((clat - pla) * 111320.0) ** 2 + ((clon - plo) * 111320.0 * np.cos(np.radians(pla))) ** 2
                    tj = int(np.argmin(d2p))
                    if np.sqrt(d2p[tj]) <= float(self.cfg["coarse_fallback"].get("inject_max_m", 300.0)) and tj not in inj_tiles:
                        inj_tiles.append(tj)
                if inj_tiles:
                    top = np.concatenate([inj_tiles, np.asarray([int(t) for t in top if int(t) not in inj_tiles], dtype=np.int64)])[:max(len(top), len(inj_tiles))].astype(np.int64)
                    dbg["retrieval_top"] = [self.tid[int(i)] for i in top]
                    dbg["coarse_inject"] = dict(tiles=[self.tid[t] for t in inj_tiles], z=coarse_pre.get("z"))
                    want(1, self.cfg["topk"])
        look = [None]  # the photometric look of the pass in progress (cfg second_looks)
        entries = []  # (stage, rank, tile idx, result dict, crop tile, crop shape)
        vcands = []  # cfg verify_accept: (inliers, tile idx, H, rank, stage, look, result, crop tile) of every candidate with a homography and >= 12 inliers
        best = {"inl": -1}
        near = {"inl": -1}
        am_runs = [] if self.cfg.get("accept_model") else None  # cfg accept_model (default off): windows of every matched candidate, for the veto
        if am_runs is not None:
            mm.LOG_WINDOWS = True  # the windows (index, inliers, H) of each candidate; logging only, results unchanged
        look = [self.cfg.get("primary_look")]  # the photometric look of the pass in progress (cfg second_looks); hif_fine_v1 audit 4c: cfg primary_look (default None) = the first pass's look
        vcands = []  # cfg verify_accept: (inliers, tile idx, H, rank, stage, res, crop tile) of every candidate with a homography and >= 12 inliers

        def ambiguous(b):
            """cfg ambiguity_rho: an answer is refused when a candidate on a DIFFERENT place (tile centre > 600 m away) also got >= rho x its inliers: repetitive terrain / no real match (a wrong answer costs -20)."""
            rho = self.cfg.get("ambiguity_rho") or 0
            if not rho or b["inl"] < 0:
                return False
            if not hasattr(self, "_ixa"):
                self._ixa = {t: i for i, t in enumerate(self.tid)}
            ix = self._ixa
            la0, lo0 = (self.T.lat_min.values[ix[b["tile_id"]]] + self.T.lat_max.values[ix[b["tile_id"]]]) / 2, (self.T.lon_min.values[ix[b["tile_id"]]] + self.T.lon_max.values[ix[b["tile_id"]]]) / 2
            far = 0
            for c in dbg.get("candidates", []):
                if not c["ok"] or c["tile"] == b["tile_id"]:
                    continue
                la, lo = (self.T.lat_min.values[ix[c["tile"]]] + self.T.lat_max.values[ix[c["tile"]]]) / 2, (self.T.lon_min.values[ix[c["tile"]]] + self.T.lon_max.values[ix[c["tile"]]]) / 2
                if np.hypot((la - la0) * 111320.0, (lo - lo0) * 111320.0 * np.cos(np.radians(la0))) > 600.0:
                    far = max(far, c["inliers"])
            b["far"] = far
            return far >= rho * b["inl"]

        def candidate(rank, policy, stage_name):
            nonlocal best, t_match, t_crop
        qshape = q05.shape
        t_match = t_crop = 0.0

        def ambiguous(b, rivals_ok=False):
            """cfg ambiguity_rho: an answer is refused when a candidate on a DIFFERENT place (tile centre > 600 m away) also got >= rho x its inliers: repetitive terrain / no real match (a wrong answer costs -20).
            rivals_ok (veto_verify, 5 Dec): with ambiguity_pos, only rivals that passed the geometry gate count (a verify answer has as few as 20 inliers, so any 10-inlier junk homography would refuse it)."""
            rho = self.cfg.get("ambiguity_rho") or 0
            if not rho or b["inl"] < 0:
                return False
            if not hasattr(self, "_ixa"):
                self._ixa = {t: i for i, t in enumerate(self.tid)}
            ix = self._ixa
            if self.cfg.get("ambiguity_pos"):   # TM6 (2 Dec, default off): rivals by MATCHED ground position (any candidate with a homography, valid or not), > k sigma away
                cam = rec["camera"]; sg = float(np.hypot(8.0, 3.0 * max(float(rec["height_agl_m"]), 100.0) / float(cam["f_px"])))
                dmin = float(self.cfg.get("ambiguity_min_sigma", 8.0)) * sg
                la0, lo0 = uav_position.ground_point(b["res"]["H"], b.get("qshape", qshape), b["tile"], b["shape"])   # a verify answer from the gsd retry has its own query shape
                far = 0
                for c in dbg.get("candidates", []):
                    if c.get("glat") is None or (rivals_ok and not c.get("ok")):
                        continue
                    if np.hypot((c["glat"] - la0) * 111320.0, (c["glon"] - lo0) * 111320.0 * np.cos(np.radians(la0))) > dmin:
                        far = max(far, c["inliers"])
                b["far"] = far
                return far >= rho * b["inl"]
            la0, lo0 = (self.T.lat_min.values[ix[b["tile_id"]]] + self.T.lat_max.values[ix[b["tile_id"]]]) / 2, (self.T.lon_min.values[ix[b["tile_id"]]] + self.T.lon_max.values[ix[b["tile_id"]]]) / 2
            far = 0
            for c in dbg.get("candidates", []):
                if not c["ok"] or c["tile"] == b["tile_id"]:
                    continue
                la, lo = (self.T.lat_min.values[ix[c["tile"]]] + self.T.lat_max.values[ix[c["tile"]]]) / 2, (self.T.lon_min.values[ix[c["tile"]]] + self.T.lon_max.values[ix[c["tile"]]]) / 2
                if np.hypot((la - la0) * 111320.0, (lo - lo0) * 111320.0 * np.cos(np.radians(la0))) > 600.0:
                    far = max(far, c["inliers"])
            b["far"] = far
            return far >= rho * b["inl"]

        def candidate(rank, policy, stage_name):
            nonlocal best, t_match, t_crop
            ti = int(top[rank - 1])
            fut = futures[ti]
            if self.cfg.get("crop_guard") and not fut.done():   # cfg crop_guard (default off): a candidate whose crop is not ready yet and would not fit in the time left is skipped,
                need = self.last_candidate_s + max(self.last_crop_read_s, self.last_crop_wait_s) + 0.5      # so a frame never runs past its budget waiting on a map read
                if late[0] and self.cfg.get("verify_accept") and self.cfg.get("verify_end", True):   # the reserve is for the end-of-chain verify (cfg verify_end)
                    need += float(self.cfg.get("verify_reserve_s") or 0)
                if remaining() < need:
                    dbg.setdefault("crop_skipped", []).append([stage_name, rank, round(remaining(), 2), round(need, 2)])
                    return False
            tc0, lcs0 = time.perf_counter(), self.last_candidate_s  # cfg cand_wall_budget (below)
            t0 = time.perf_counter()
            gray, tile = fut.result()
            cw = time.perf_counter() - t0
            t_crop += cw
            cr = float(tile.get("_t_read") or 0.0)
            self.last_crop_wait_s = max(min(cw, 8.0), 0.5 * self.last_crop_wait_s)
            self.last_crop_read_s = max(min(cr, 8.0), 0.5 * self.last_crop_read_s)
            t0 = time.perf_counter()
            g_raw, q_raw, rq_raw, gm_raw = gray, q05, self._rq, self._g  # verify_accept: this candidate's own raw crop and query (futures / q05 change with the gsd retry and pending crops are cancelled before verify)
            gray, q_use = apply_look(gray, q05, look[0])
            if self.cfg.get("match_dump"):
                mm.DUMP = []
            if self.cfg.get("match_canvas") == "fit":
                me.EDM_W, me.EDM_H = fit_canvas(q_use.shape[0], q_use.shape[1])
            res, nwin = mm.match_candidate(self.match, "loftr", q_use, gray, self.cfg["early_exit"], policy, pool=self.cfg.get("pool_ransac") or (10 ** 9 if self.cfg.get("pool_log") else None))  # pool_ransac / pool_log (default off): see scripts/match_minima.py
            if self.cfg.get("match_canvas") == "fit":
                me.EDM_W, me.EDM_H = 640, 480
            if (self.cfg.get("slow_factor") or 1) > 1:  # research only: a device slow_factor times slower than this one (sleep injection), to test the deadline logic
                time.sleep((self.cfg["slow_factor"] - 1) * (time.perf_counter() - t0))
            dt = time.perf_counter() - t0
            if self.cfg.get("match_dump") and mm.DUMP is not None:  # research only: raw matches of every window, for offline accept-statistics
                d = mm.DUMP
                mm.DUMP = None
                os.makedirs(self.cfg["match_dump"], exist_ok=True)
                np.savez_compressed(os.path.join(self.cfg["match_dump"], f"{rec[chr(110)+chr(97)+chr(109)+chr(101)]}__{stage_name}_{rank}_{look[0] or chr(45)}.npz"), win=np.concatenate([np.full(len(x[1]), x[0]) for x in d]) if d else np.zeros(0), mk0=np.concatenate([x[1] for x in d]).astype(np.float32) if d else np.zeros((0, 2), np.float32), mk1=np.concatenate([x[2] for x in d]).astype(np.float32) if d else np.zeros((0, 2), np.float32), conf=np.concatenate([x[3] for x in d]).astype(np.float32) if d else np.zeros(0, np.float32), qshape=np.array(q_use.shape), tshape=np.array(gray.shape), tile=self.tid[ti], inliers=res["inliers"], H=np.array(res["H"] if res["H"] is not None else np.zeros((3, 3))))
            t_match += dt
            self.last_candidate_s = max(min(dt, 8.0), 0.5 * self.last_candidate_s)  # capped: one transient stall (a 24 s candidate seen once) used to lock matching off for the rest of the run (budget check below needs 1.5 x this)
            ok = res["H"] is not None and homography_ok(res["H"], qshape[1], qshape[0], gray.shape[1], gray.shape[0])
            sim = homography_similarity(res["H"], qshape[1], qshape[0]) if ok else None
            ok = ok and self.gate_ok(res["H"], qshape[1], qshape[0], res["inliers"], alt=self._tile_alt(ti))
            thr = self.thr_of(rank, stage_name)
            if look[0] is not None and self.cfg.get("look_accept_min"):  # an answer found only on a second look (an extra try) needs more inliers
                thr = max(thr, self.cfg["look_accept_min"])
            entries.append((stage_name, rank, res["inliers"], ok))
            pvc_ = self.cfg.get("pose_verify")
            if pvc_ and ok and int(pvc_.get("min_inl", 40)) <= res["inliers"] < thr:  # audit 20 Nov: a near miss kept for the pose-plausibility check (default off)
                self._pv.append(dict(inl=res["inliers"], res=res, tile=tile, shape=gray.shape, rank=rank, stage=stage_name, tile_id=self.tid[ti], gray=gray))
            if am_runs is not None:  # cfg accept_model (Stage 4 veto): every window this candidate ran, with validity and position
                am_runs.append(self._am_windows(res, tile, gray.shape, qshape, ti, rec, stage_name, rank, policy))
            if self.cfg.get("verify_accept") and res["H"] is not None and res["inliers"] >= 12:
                vcands.append((res["inliers"], ti, np.asarray(res["H"], np.float64), rank, stage_name, look[0], res, tile, g_raw, q_raw, rq_raw, gm_raw, bool(ok)))   # [12] ok: passed homography_ok + the geometry gate
            gpos = {}
            if self.cfg.get("ambiguity_pos") and res["H"] is not None:   # TM6: this candidate's matched ground point, for the ambiguity check (cheap: no pose)
                try:
                    _g = uav_position.ground_point(res["H"], qshape, tile, gray.shape); gpos = dict(glat=round(float(_g[0]), 7), glon=round(float(_g[1]), 7))
                except Exception:
                    gpos = {}
            dbg.setdefault("candidates", []).append(dict(stage=stage_name, rank=rank, **({} if look[0] is None else dict(look=look[0])), tile=self.tid[ti], inliers=res["inliers"], ok=bool(ok), s=round(dt, 3), cw=round(cw, 3), cr=round(cr, 3), **gpos,
                                                         **({} if sim is None else dict(h_scale=round(sim[0], 3), h_rot=round(sim[1], 1))), **({} if res.get("pooled_inl") is None else dict(pooled=res["pooled_inl"])), **({} if res.get("nwin") is None else dict(nwin=res["nwin"])), **self._match_feats(res, qshape),
                                                         **(self.shadow(res, tile, gray.shape, rec, qshape) if self.cfg.get("log_shadow") else {})))
            wk, mg = self.cfg.get("weak_defer") or 0, self.cfg.get("weak_defer_margin") or 0
            need = best["inl"] * mg if (mg and 0 <= best["inl"] < wk) else 0  # a weak accept is replaced only by a clearly stronger candidate
            if ok and res["inliers"] >= thr and res["inliers"] > best["inl"] and res["inliers"] >= need:
                best = dict(inl=res["inliers"], res=res, tile=tile, shape=gray.shape, rank=rank, stage=stage_name, policy=policy, tile_id=self.tid[ti], gray=gray)
                if not ambiguous(best):
                    emit(self.result(best, rec, qshape, dbg))  # a verified proposal: kept if the deadline hits
            elif stage_name == "top5" and ok and self.cfg["two_pass_min"] <= res["inliers"] < thr and res["inliers"] > near["inl"]:
                near.update(inl=res["inliers"], res=res, tile=tile, gray=gray, q=q_use, rank=rank, ti=ti, raw=(g_raw, q_raw, rq_raw, gm_raw))  # a near miss: its H places the footprint for the second pass
            if self.cfg.get("cand_wall_budget"):  # cfg cand_wall_budget (default off): the next-candidate guard uses this candidate's whole wall time (crop wait, matcher,
                # logging hook, verify bookkeeping), not the matcher time only, and a matcher-cache hit (< 0.05 s) leaves the estimate as it was instead of halving it
                self.last_candidate_s = lcs0 if dt < 0.05 else max(min(time.perf_counter() - tc0, 8.0), 0.5 * lcs0)
            return ok

        def second_pass():
            """Match the best near miss again on a tight crop (two_pass_margin x its predicted footprint, centred on it), accepted at the same threshold; H and the inlier points go back to the full crop's pixels."""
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
            res, _ = mm.match_candidate(self.match, "loftr", near["q"], sub, self.cfg["early_exit"], "grid")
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
            if self.cfg.get("log_shadow"):
                info.update(self.shadow(res, near["tile"], gray.shape, rec, qshape), ok=bool(homography_ok(res["H"], w, h, gray.shape[1], gray.shape[0]) and self.gate_ok(res["H"], w, h)))
            ok2 = bool(homography_ok(res["H"], w, h, gray.shape[1], gray.shape[0]) and self.gate_ok(res["H"], w, h, alt=self._tile_alt(near["ti"]) if "ti" in near else None))
            if self.cfg.get("verify_two_pass") and self.cfg.get("verify_accept") and res["inliers"] >= 12 and "raw" in near:
                # cfg verify_two_pass (5 Dec, default off): the tightened near miss is offered to verify-accept like any other candidate
                vcands.append((res["inliers"], near["ti"], np.asarray(res["H"], np.float64), near["rank"], "two_pass", look[0], res, near["tile"], *near["raw"], ok2))
            if ok2 and res["inliers"] >= self.thr_of(near["rank"], "top5"):  # 26 Nov fix: the second pass uses the candidate's own bar (x1.50 below 1 km with NADIR_LOWALT_THR)
                best = dict(inl=res["inliers"], res=res, tile=near["tile"], shape=gray.shape, rank=near["rank"], stage="two_pass", policy="grid", tile_id=self.tid[int(top[near["rank"] - 1])], gray=near["gray"])
                info["accepted"] = True
                if not ambiguous(best):     # 5 Dec: as every other fine proposal, sent only if not ambiguous against the candidates so far (the final veto still runs)
                    emit(self.result(best, rec, qshape, dbg))

        mid = [False]       # cfg verify_mid: True while the dense / regsd retries run
        late = [False]      # set once the top-5 stage is done: the stages after it keep cfg verify_reserve_s for verify (below)

        def can_continue():
            r = remaining()
            if self.cfg.get("crop_aware_budget"):   # cfg crop_aware_budget (default off): the next candidate costs its matching AND the wait for its map crop
                est = self.last_candidate_s + self.last_crop_wait_s
                vr = float(self.cfg.get("verify_reserve_s") or 0) if (late[0] and self.cfg.get("verify_accept") and self.cfg.get("verify_end", True)) else 0.0
                return r > 1.5 * est + 0.5 + vr
            vr = float(self.cfg.get("verify_reserve_s") or 0)     # cfg verify_reserve_s (default 0 = off): after the top-5 stage, start a candidate only if
            if late[0] and vr > 0 and self.cfg.get("verify_accept") and self.cfg.get("verify_end", True):  # it can finish and still leave vr s, so verify (needs > 3 s) runs; on the Orin NX the
                return r > 1.5 * self.last_candidate_s + 0.5 + vr      # late stages used to eat the clock and verify never ran
            vm = float(self.cfg.get("verify_mid") or 0)          # cfg verify_mid (default 0 = off): reserve (s) kept only while dense / regsd run; verify then runs
            if mid[0] and vm > 0 and self.cfg.get("verify_accept"):  # right after regsd (before fallback / centre), which then use all time left
                return r > 1.5 * self.last_candidate_s + 0.5 + vm
            return r > 1.5 * self.last_candidate_s + 0.5

        # z rescue: the photometric check (verify_z). Config names z_rescue_* (nadirx/config.py Z_RESCUE_KEYS) arrive here as verify_*.
        def run_z_rescue(key, clock_cut=False, rule=None, any_rank=False):
            """verify_z on the 8 highest-inlier candidates so far; answers the frame if one passes cfg verify_accept. key: the debug field (verify / verify_mid).
            clock_cut (main PR 11, end-of-chain verify unless veto_before_verify): each z call checks the frame clock, and a cut candidate means nothing is accepted.
            rule / any_rank (cfg verify_late): another [T, Z, m] for this pass; any_rank: every candidate of the pool may win, not only the top 8.
            m = None: no far-rival comparison at all; an unscored candidate then does not void the pass."""
            nonlocal best
            va = rule or self.cfg.get("verify_accept")
            t0 = time.perf_counter()
            # cfg verify_pool (5 Dec, default 8): how many candidates (by inliers) are scored. Only the top 8 can win; the rest are scored as
            # far rivals, so a rival with a strong edge peak but fewer inliers is seen (z runs on the GPU with v2_verify fused)
            vtop = sorted(vcands, key=lambda c: -c[0])[:max(8, int(self.cfg.get("verify_pool") or 8))]
            cut = []    # candidates left unscored because the frame clock ran out (clock_cut only)

            def vz(c):
                if clock_cut and remaining() <= 0:
                    cut.append(c[3])
                    return float("nan")
                return verify_z(c[9], c[8], c[2])
            vt = int(self.cfg.get("verify_threads") or 1)  # orin_speed_ups: the z calls at once (CPU work in OpenCV / numpy, which release the GIL); same values, same order; 1 = as best-ship
            if vt > 1:
                with ThreadPoolExecutor(vt) as ex:
                    zs = list(ex.map(vz, vtop))
            else:
                zs = [vz(c) for c in vtop]
            da_ = self.cfg.get("deep_accept")  # [min_rank, thr] (default off): a candidate at rank >= min_rank needs at least thr inliers
            gonly = bool(self.cfg.get("verify_gate_only"))   # cfg verify_gate_only (5 Dec, default off): only a candidate that passed the geometry gate can win; gate-rejected ones are still scored as far rivals
            ok_i = [i for i, c in enumerate(vtop) if (any_rank or i < 8) and (c[12] or not gonly) and c[0] >= va[0] and np.isfinite(zs[i]) and not (da_ and c[3] >= da_[0] and c[0] < da_[1])]
            info = dict(z=[None if not np.isfinite(z) else round(z, 2) for z in zs], inliers=[c[0] for c in vtop], accepted=False,
                        cands=[[int(c[3]), c[4], c[5]] for c in vtop], gate=[c[12] for c in vtop])  # logging only: (rank, stage, look) of each z, for the abstention layer
            if cut:
                info["cut"] = len(cut)
            if cut and va[2] is not None:     # an unscored candidate could be the far rival the margin needs: accept nothing (a wrong answer costs -20)
                pass
            elif ok_i:
                b = max(ok_i, key=lambda i: zs[i])
                if self.cfg.get("verify_far_pos"):
                    # cfg verify_far_pos (5 Dec, default off): a far rival is a candidate whose MATCHED ground point is more than ambiguity_min_sigma
                    # sigma from the winner's (as the position veto), not one on a tile whose centre is 600 m away: two tiles that matched the same
                    # spot are not rivals, and a rival on the winner's own tile that matched elsewhere is seen
                    cam = rec["camera"]; sg = float(np.hypot(8.0, 3.0 * max(float(rec["height_agl_m"]), 100.0) / float(cam["f_px"])))
                    dmin = float(self.cfg.get("ambiguity_min_sigma", 8.0)) * sg

                    def gp(c):
                        try:
                            return uav_position.ground_point(c[2], c[9].shape, c[7], c[8].shape)
                        except Exception:
                            return None
                    g0 = gp(vtop[b])
                    def is_far(c):
                        g = gp(c)
                        if g0 is None or g is None:
                            return True     # cannot place it: count it as a rival (the safe side)
                        return np.hypot((g[0] - g0[0]) * 111320.0, (g[1] - g0[1]) * 111320.0 * np.cos(np.radians(g0[0]))) > dmin
                else:
                    cen = lambda ti: ((self.T.lat_min.values[ti] + self.T.lat_max.values[ti]) / 2, (self.T.lon_min.values[ti] + self.T.lon_max.values[ti]) / 2)
                    la0, lo0 = cen(vtop[b][1])
                    is_far = lambda c: np.hypot((cen(c[1])[0] - la0) * 111320.0, (cen(c[1])[1] - lo0) * 111320.0 * np.cos(np.radians(la0))) > 600.0
                far = max([zs[i] for i, c in enumerate(vtop) if i != b and np.isfinite(zs[i]) and is_far(c)] + [-9.0])
                if zs[b] >= va[1] and (va[2] is None or zs[b] >= far + va[2]):
                    c = vtop[b]
                    best = dict(inl=c[0], res=c[6], tile=c[7], shape=c[8].shape, rq=c[10], g=c[11], rank=c[3], stage="verify", policy="grid", tile_id=self.tid[c[1]], gray=c[8], qshape=c[9].shape)
                    info.update(accepted=True, rank=c[3], stage=c[4], look=c[5], far=round(far, 2))
                    if self.cfg.get("veto_verify") and ambiguous(best, rivals_ok=True):   # cfg veto_verify (5 Dec, default off): the position veto on a verify answer too, gate-passing rivals only
                        info.update(accepted=False, vetoed_far=best.get("far"))
                        dbg["ambiguous_far"] = best.get("far")
                        best = {"inl": -1}
            info["s"] = round(time.perf_counter() - t0, 3)
            dbg[key] = info
            return bool(info["accepted"])

        def run_stages(stages=("top5", "fallback", "centre")):
            nonlocal q05, qshape
            if "top5" in stages:
                k = self.cfg["topk"]
                for rank in range(1, min(k, len(top)) + 1):
                    if not can_continue():
                        break
                    candidate(rank, "grid", "top5")
                    if self.cfg.get("early_stop_inl") and best["inl"] >= self.cfg["early_stop_inl"]:
                        break  # cfg early_stop_inl (default off): a valid candidate this strong ends the top-5 stage
                late[0] = True
                if best["inl"] < 0 and self.cfg["two_pass"] and near["inl"] >= 0 and can_continue():
                    second_pass()
                mid[0] = True
                if best["inl"] < 0 and self.cfg.get("dense_windows"):  # cfg dense_windows (default off): the top-5 again with a denser window grid
                    me.STARTS_DENSITY = float(self.cfg["dense_windows"])
                    try:
                        for rank in range(1, min(k, len(top)) + 1):
                            if best["inl"] >= 0 or not can_continue():
                                break
                            candidate(rank, "grid", "dense")
                    finally:
                        me.STARTS_DENSITY = 1.0
                if best["inl"] < 0 and self.cfg.get("gsd_retry") and self._g is not None:  # cfg gsd_retry (default off), e.g. [1.5]: the top-5 again at a coarser matching gsd (query and crops regenerated), only for frames still unanswered
                    for mult in self.cfg["gsd_retry"]:
                        if best["inl"] >= 0 or not can_continue():
                            break
                        for f in futures.values():
                            f.cancel()
                        futures.clear()
                        self.cfg["_g_mult"] = float(mult)
                        try:
                            q1b, q05 = self.query_images(rec)
                            qshape = q05.shape
                            want(1, k)
                            for rank in range(1, min(k, len(top)) + 1):
                                if best["inl"] >= 0 or not can_continue():
                                    break
                                candidate(rank, "grid", "regsd")
                        finally:
                            self.cfg["_g_mult"] = 1.0
                        if best["inl"] < 0:  # nothing found: back to the primary gsd for the stages below
                            q1b, q05 = self.query_images(rec)
                            qshape = q05.shape
                            futures.clear()
                            want(1, k)
                mid[0] = False
                if best["inl"] < 0 and self.cfg.get("verify_mid") and self.cfg.get("verify_accept") and vcands and remaining() > float(self.cfg.get("verify_mid_min_s", 3.0)):
                    if run_z_rescue("verify_mid", clock_cut=bool(self.cfg.get("verify_clock_stop"))):   # answered before the late stages: emit now so a deadline keeps it
                        emit(self.result(best, rec, qshape, dbg))
            for st in (self.cfg.get("stage_order") or ("fallback", "centre")):  # cfg stage_order (default fallback then centre): the order of the two late stages (G3 budget probe)
                if st == "fallback" and "fallback" in stages and best["inl"] < max(0, self.cfg.get("weak_defer") or 0):  # nothing accepted, or (weak_defer) only a weak accept: the best top-5 candidate is under the accept threshold / the confidence bar
                    lo, hi = self.cfg["fallback_ranks"]
                    want(lo, hi)
                    for rank in range(lo, min(hi, len(top)) + 1):
                        if not can_continue():
                            break
                        candidate(rank, "grid", "fallback")
                if st == "centre" and "centre" in stages and best["inl"] < 0 and self.cfg["centre_fallback"]:
                    lo, hi = self.cfg["centre_ranks"]
                    want(lo, hi)
                    for rank in range(lo, min(hi, len(top)) + 1):
                        if not can_continue():
                            break
                        candidate(rank, "center_only", "centre")

        looks = self.cfg.get("second_looks") or []
        lstages = tuple(self.cfg.get("second_look_stages") or ("top5", "fallback", "centre"))
        early = bool(looks) and self.cfg.get("second_look_when") == "early"  # looks right after the top-5 pass, before the grid fallback (deadline-friendly)
        run_stages(("top5",) if early else ("top5", "fallback", "centre"))
        tried = []
        for lk in looks:  # a second look: the same stages on a photometric variant of the cached crops (or of the query), only while nothing is accepted
            if best["inl"] >= 0 or not can_continue():
                break
            look[0] = lk
            tried.append(lk)
            near.update(inl=-1)
            run_stages(lstages)
        if early and best["inl"] < max(0, self.cfg.get("weak_defer") or 0) and can_continue():
            look[0] = self.cfg.get("primary_look")
            near.update(inl=-1)
            run_stages(("fallback", "centre"))
        dbg["looks_tried"] = tried
        for f in futures.values():
            f.cancel()  # crops of candidates never matched (a deadline, an early answer)
        dbg["stages"]["crops_wait"] = round(t_crop, 3)  # time blocked on a crop the background threads had not finished
        dbg["stages"]["matching"] = round(t_match, 3)
        dbg["candidates_matched"] = len(entries)
        dbg["total_s"] = round(time.perf_counter() - t_start, 3)
        dbg["stage_reached"] = entries[-1][0] if entries else "none"
        # cfg veto_before_verify (fine_over; default false = main's order since PR 11): false = verify-accept first (gate verify_s_min, default 3.0 s,
        # as before PR 11; the z calls take 1.3 s median, 2.7 s p99, 5.1 s max on PARAM over 420 runs, and a call already started finishes past
        # the clock), each z call checks the clock (a cut candidate means nothing is accepted), then the ambiguity veto runs once on the fine OR
        # the verify answer. true = the order the_chosen_one arms were measured with on the Orin (J0065-J0069, J0091-J0096): the veto first, on
        # a non-verify answer only (a verify_mid answer is not re-checked; the end-of-chain verify never was), then verify with a fixed 3 s gate
        # and no per-call clock check.
        vbv = bool(self.cfg.get("veto_before_verify"))
        if vbv and best["inl"] >= 0 and best.get("stage") != "verify" and ambiguous(best):
            dbg["ambiguous_far"] = best.get("far")
            best = {"inl": -1}
        va = self.cfg.get("verify_accept")  # [min inliers T, z Z, margin m]: a frame left unanswered is answered by its best-verified candidate (>= T inliers, z >= Z and >= m above
        # the best z on a tile > 600 m away), z = verify_z on the 8 highest-inlier candidates (research probe V: TH2 +0.050, 0 new wrong in replay); default None = off
        # cfg verify_end (5 Dec, default true = unchanged): false = no end-of-chain verify-accept; verify_mid (after the top-5 / regsd stages) is
        # then the only verify pass, so a frame is never scored twice and a candidate verify_mid rejected gets no second chance
        if best["inl"] < 0 and va and vcands and self.cfg.get("verify_end", True) and remaining() > (3.0 if vbv else float(self.cfg.get("verify_s_min", 3.0))):
            run_z_rescue("verify", clock_cut=not vbv)
        vl = self.cfg.get("verify_late")   # [T, Z] or [T, Z, m] (default None = off): one more pass after the late stages (fallback ranks), its own (lower) bars; no m = no far-rival comparison
        if best["inl"] < 0 and vl and va and vcands and remaining() > 0:
            run_z_rescue("verify_late", clock_cut=True, rule=[vl[0], vl[1], vl[2] if len(vl) > 2 else None], any_rank=True)
        if not vbv and best["inl"] >= 0 and ambiguous(best):    # 4 Dec (PR 11): the final ambiguity veto runs once, after verify-accept, on the fine OR the verify answer
            dbg["ambiguous_far"] = best.get("far")
            best = {"inl": -1}
        ca = self.cfg.get("cons_accept")  # [Z, d, R]: still unanswered -> two INDEPENDENT translation searches (research probe CONS): MINIMA backbone-feature correlation over the first
        # cons_tiles crops picks the tile with the highest peak z (z >= Z and >= d above any tile > 600 m away); accepted only if a CFOG masked-NCC search on that crop peaks within R m
        if best["inl"] < 0 and ca and remaining() > 8.0:
            t0 = time.perf_counter(); info = dict(accepted=False)
            try:
                import torch.nn.functional as F
                import cfog_rank as cr
                if not hasattr(self, "_cons_lm"):  # the matcher's LoFTR (same weights file as the matcher), loaded once for its backbone only
                    from copy import deepcopy
                    repo = self.cfg.get("minima_repo") or os.environ.get("MINIMA_REPO") or str(Path.home() / "MINIMA")
                    if repo not in sys.path:
                        sys.path[:0] = [repo, os.path.join(repo, "third_party", "LoFTR_minima")]
                    from third_party.LoFTR_minima.src.loftr import LoFTR, default_cfg
                    c_ = deepcopy(default_cfg); c_["coarse"]["temp_bug_fix"] = True
                    m_ = LoFTR(config=c_); sd = torch.load(os.path.join(repo, "weights", "minima_loftr.ckpt"), map_location="cpu", weights_only=True)["state_dict"]
                    m_.load_state_dict({k[len("matcher."):] if k.startswith("matcher.") else k: v for k, v in sd.items()}, strict=True)
                    self._cons_lm = m_.to("cuda").eval()
                lm = self._cons_lm; dt_ = torch.float32

                def bfeat(img):
                    h8, w8 = img.shape[0] // 8 * 8, img.shape[1] // 8 * 8
                    x = torch.from_numpy(img[:h8, :w8].astype(np.float32) / 255)[None, None].to("cuda", dt_)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        return F.normalize(lm.backbone(x)[0].float(), dim=1)
                qd = bfeat(q05)
                qm8 = torch.from_numpy(cv2.resize(cv2.erode((q05 > 0).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (qd.shape[3], qd.shape[2]), interpolation=cv2.INTER_NEAREST)).to("cuda")
                g_ = self._g if self._g is not None else self.cfg["crop_gsd"]; rows = []
                for rank in range(1, min(int(self.cfg.get("cons_tiles", 10)), len(top)) + 1):
                    if remaining() < 4.0:
                        break
                    ti = int(top[rank - 1])
                    gray, tile = futures[ti].result() if (ti in futures and not futures[ti].cancelled()) else self.crop(ti, self._g, float(max(q05.shape)) * g_)
                    if gray.shape[0] <= q05.shape[0] or gray.shape[1] <= q05.shape[1]:
                        continue
                    with torch.no_grad():
                        ncc = F.conv2d(bfeat(gray), qd * qm8)[0, 0] / qm8.sum().clamp(min=1)
                    v = ncc.flatten(); pk = int(torch.argmax(v)); py, px = divmod(pk, ncc.shape[1])
                    z = float((v[pk] - ncc.mean()) / (ncc.std() + 1e-9))
                    la, lo, Ht = _translation_pos(self, px * 8.0, py * 8.0, tile, gray.shape, rec, q05.shape)
                    rows.append(dict(rank=rank, ti=ti, z=z, lat=la, lon=lo, H=Ht, tile=tile, gray=gray))
                if rows:
                    b = max(rows, key=lambda r: r["z"])
                    cen = lambda ti: ((self.T.lat_min.values[ti] + self.T.lat_max.values[ti]) / 2, (self.T.lon_min.values[ti] + self.T.lon_max.values[ti]) / 2)
                    c0 = cen(b["ti"]); dm = lambda a, c: float(np.hypot((a[0] - c[0]) * 111320.0, (a[1] - c[1]) * 111320.0 * np.cos(np.radians(c[0]))))
                    far = max([r["z"] for r in rows if dm(cen(r["ti"]), c0) > 600.0] + [-9.0])
                    info.update(z=round(b["z"], 2), far=round(far, 2), rank=b["rank"])
                    if b["z"] >= ca[0] and b["z"] >= far + ca[1]:
                        qf = torch.from_numpy(cr.cfog(q05, 9, 1.0)).to("cuda")
                        qm = torch.from_numpy(cv2.erode((q05 > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)).to("cuda")
                        Fm, Fsq, shp = cr.map_fft(torch.from_numpy(cr.cfog(b["gray"], 9, 1.0)).to("cuda"))
                        nc = torch.nan_to_num(cr.masked_ncc(Fm, Fsq, shp, qf, qm, b["gray"].shape[0], b["gray"].shape[1]), nan=-1.0)
                        cy, cx = divmod(int(torch.argmax(nc.flatten())), nc.shape[1])
                        la2, lo2, _ = _translation_pos(self, float(cx), float(cy), b["tile"], b["gray"].shape, rec, q05.shape)
                        agree = dm((b["lat"], b["lon"]), (la2, lo2)); info["agree_m"] = round(agree, 1)
                        if agree <= ca[2]:
                            best = dict(inl=0, res=dict(H=b["H"], inliers=0, inlier_pts=[]), tile=b["tile"], shape=b["gray"].shape, rank=b["rank"], stage="cons", policy="corr", tile_id=self.tid[b["ti"]])
                            info["accepted"] = True
            except Exception as exc:  # a research path must never cost an answer the pipeline would give
                import traceback
                info["error"] = type(exc).__name__; info["where"] = traceback.format_exc().splitlines()[-4:]
            info["s"] = round(time.perf_counter() - t0, 3); dbg["cons"] = info
        pvc = self.cfg.get("pose_verify")
        if pvc and best["inl"] < 0 and self._pv and remaining() > float(pvc.get("min_s", 3.0)):
            # audit 20 Nov (default off): pose plausibility. A true match must give a camera pose consistent with the IMU (tilt within a few deg, heading, scale); a wrong one gives a
            # random pose. The best near misses (valid geometry, inliers below the bar) are re-examined with the refined + DEM image tilt; logged, and accepted only under cfg accept.
            t0 = time.perf_counter(); logs = []; acc = pvc.get("accept"); pick = None
            for c in sorted(self._pv, key=lambda c: -c["inl"])[:int(pvc.get("keep", 3))]:
                try:
                    rq_ = self._rq
                    d_ = self._image_tilt(c, rq_)
                    sc_, rot_ = homography_similarity(c["res"]["H"], 2 * rq_.centre[0], 2 * rq_.centre[1])
                    ray_ = OB.position_ray(c["res"]["H"], rq_, c["tile"], c["shape"], 1.0)
                    ent = dict(rank=c["rank"], stage=c["stage"], inl=c["inl"], tilt=None if d_ is None else [round(float(v), 3) for v in d_], scale=round(float(sc_), 4), rot=round(float(rot_), 2), lat=ray_["lat"], lon=ray_["lon"])
                    logs.append(ent)
                    if acc and pick is None and d_ is not None and c["inl"] >= int(acc.get("min_inl", 60)) and float(np.hypot(*d_)) <= float(acc["tilt_max"]) and abs(float(rot_)) <= float(acc["rot_max"]) and abs(float(sc_) - 1.0) <= float(acc["scale_tol"]):
                        pick = c
                except Exception as exc:
                    logs.append(dict(error=type(exc).__name__))
            dbg["pose_verify"] = dict(cands=logs, s=round(time.perf_counter() - t0, 3), accepted=pick is not None)
            if pick is not None:
                best = dict(inl=pick["inl"], res=pick["res"], tile=pick["tile"], shape=pick["shape"], rank=pick["rank"], stage="pose_verify", policy="grid", tile_id=pick["tile_id"])
        if best["inl"] < 0 and self.coarse is not None and (coarse_pre is not None or (self.coarse.early_below_m is None or rec["height_agl_m"] >= self.coarse.early_below_m) and remaining() > self.coarse.min_remaining):  # coarse-final fallback: only a frame still unanswered, only at z >= z_min (early mode: a result computed before matching is used without needing time now)
            t0 = time.perf_counter()
            try:
                cr_ = coarse_pre if coarse_pre is not None else self.coarse.locate(rec)
            except Exception as exc:  # a fallback must never cost an answer the pipeline would give
                cr_ = dict(z=None, error=type(exc).__name__)
            info = dict(z=None if cr_ is None or cr_.get("z") is None else round(cr_["z"], 2), level=None if cr_ is None else cr_.get("level"), accepted=False, s=round(time.perf_counter() - t0, 3) if coarse_pre is None else dbg["stages"]["coarse_early"], early=coarse_pre is not None)
            if cr_ is not None and cr_.get("error"):
                info["error"] = cr_["error"]
            dbg["coarse"] = info
            if cr_ is not None and cr_.get("z") is not None and cr_["z"] >= self.coarse.z_min and remaining() > 0.3:
                info["accepted"] = True
                lat, lon = self.map_shift(cr_["lat"], cr_["lon"])
                dbg["answer"] = dict(rank=0, stage="coarse", policy="corr", inliers=0, z=info["z"])
                dbg["stages"]["coarse"] = info["s"]
                return dict(status="matched", latitude=lat, longitude=lon, confidence=float(cr_["z"]), debug=dbg)
        if best["inl"] < 0:
            dbg["answer"] = None
            if self.cfg.get("ambiguity_pos") and dbg.get("ambiguous_far") is not None and _em["conf"] is not None:   # TM7 fix (2 Dec): the final ambiguity refusal also withdraws a proposal already emitted (else the runner keeps it)
                dbg["revoked"] = _em["conf"]
                return dict(status="no_match", revoke=True, debug=dbg)
            rw = self.cfg.get("revoke_weak")  # [B] the final decision is no_match but a weak proposal (< rw inliers) was emitted earlier (an ambiguity found later, e.g. a far rival tile):
            if rw is not None and _em["conf"] is not None and _em["conf"] < rw:  # revoke it (the runner otherwise keeps the last matched proposal). Logged; a strong proposal is never revoked.
                dbg["revoked"] = _em["conf"]
                return dict(status="no_match", revoke=True, debug=dbg)
            return dict(status="no_match", debug=dbg)
        if self.cfg.get("log_answer_z") and best["stage"] != "cons" and remaining() > 1.0:  # research probe AZ (default off, logs only): verify_z of the accepted placement, for a veto study
            try:
                self._tixa = getattr(self, "_tixa", None) or {t: i for i, t in enumerate(self.tid)}; ti = int(self._tixa[best["tile_id"]]); gray = futures[ti].result()[0] if ti in futures and not futures[ti].cancelled() else None
                if gray is None or gray.shape != tuple(best["shape"]):
                    gray = self.crop(ti, self._g, float(max(q05.shape)) * (self._g if self._g is not None else self.cfg["crop_gsd"]))[0]
                dbg["answer_z"] = round(float(verify_z(q05, gray, np.asarray(best["res"]["H"], np.float64))), 3) if gray.shape == tuple(best["shape"]) else None
            except Exception as exc:
                dbg["answer_z"] = type(exc).__name__
        if am_runs is not None and best["stage"] not in ("cons", "coarse"):
            v = self._am_decide(am_runs, best, rec, qshape)
            dbg["accept_model"] = v
            if v.get("vetoed"):  # the relational model says this answer is likely wrong: no answer, and revoke the proposals already sent
                dbg["vetoed_answer"], dbg["answer"] = dict(stage=best["stage"], rank=best["rank"], inliers=best["inl"], lat=v["lat"], lon=v["lon"]), None
                return dict(status="no_match", revoke=True, debug=dbg)
        self._nframes = getattr(self, "_nframes", 0) + 1
        if self._nframes <= 30:
            _memlog(self.cfg.get("mem_report"), "after_frame_%d" % self._nframes)
        cfv = self.cfg.get("coarse_fallback") if isinstance(self.cfg.get("coarse_fallback"), dict) else {}
        if cfv.get("veto_m") and self.coarse is not None and coarse_pre is not None and coarse_pre.get("z") is not None and coarse_pre["z"] >= self.coarse.z_min and rec["height_agl_m"] < float(cfv.get("veto_below_m", 150.0)) and best["stage"] != "coarse":
            # coarse-final veto (cfg coarse_fallback.veto_m, default off; Round 6 rule): below veto_below_m, when the guarded coarse-final peak (z >= z_min) is more than veto_m from LoFTR's accepted answer, the coarse-final answer replaces it (no inlier condition)
            out = self.result(best, rec, qshape, dbg, final=True)
            clat, clon = self.map_shift(coarse_pre["lat"], coarse_pre["lon"])
            dm = float(np.hypot((out["latitude"] - clat) * 111320.0, (out["longitude"] - clon) * 111320.0 * np.cos(np.radians(clat))))
            dbg["veto"] = dict(dist_m=round(dm, 1), z=round(float(coarse_pre["z"]), 2), applied=dm > float(cfv["veto_m"]))
            if dm > float(cfv["veto_m"]):
                dbg["answer"] = dict(rank=0, stage="coarse", policy="veto", inliers=0, z=round(float(coarse_pre["z"]), 2))
                return dict(status="matched", latitude=clat, longitude=clon, confidence=float(coarse_pre["z"]), debug=dbg)
            return out
        return self.result(best, rec, qshape, dbg, final=True)

    def _am_windows(self, res, tile, shape, qshape, ti, rec, stage_name, rank, policy):
        """cfg accept_model: [inliers, valid, lat, lon, H or None] of every window of one matched candidate (valid = homography_ok and gate_ok, as the
        chain tests a candidate; position for valid windows with >= 8 inliers; H kept for >= 10 inliers), as hif_fine_v1 ft_code/stage4_accept.py reads them."""
        gsd = float(self.cfg.get("_g_mult") or 1.0) if stage_name == "regsd" else 1.0
        W = []
        for w in res.get("wins") or []:
            inl, H = int(w[1]), w[2]
            row = [inl, False, None, None, None]
            if H is not None:
                Hf = np.asarray(H, np.float64)
                row[1] = bool(homography_ok(Hf, qshape[1], qshape[0], shape[1], shape[0]) and self.gate_ok(Hf, qshape[1], qshape[0], inl, alt=self._tile_alt(ti)))
                if row[1] and inl >= 8:
                    try:
                        o = self.result(dict(inl=inl, res=dict(H=Hf.tolist(), inliers=inl), tile=tile, shape=shape, rank=0, stage="am", policy=policy), rec, qshape, {}, final=False)
                        row[2], row[3] = float(o["latitude"]), float(o["longitude"])
                    except Exception:
                        pass
                if inl >= 10:
                    row[4] = Hf / Hf[2, 2]
            W.append(row)
        return dict(gsd=gsd, policy=policy, rank=rank, wins=W)

    def _am_decide(self, runs, best, rec, qshape):
        """cfg accept_model = path of the JSON fitted by hif_fine_v1 ft_code/stage4_accept.py --final (features, mu, sd, w, tau). P(answer within 8 sigma) from 10
        relational features of the answer (no truth): inliers / bar, best rival placement > 4 sigma away / inliers, other candidates agreeing within 2 sigma,
        agreeing windows in the answer's crop, |log homography scale|, gsd-retry agreement, stage, altitude. Vetoed when P < tau."""
        if not hasattr(self, "_am"):
            self._am = json.load(open(self.cfg["accept_model"]))
        M = self._am
        o = self.result(best, rec, qshape, {}, final=False)
        lat, lon = float(o["latitude"]), float(o["longitude"])
        alt = float(rec["height_agl_m"])
        sig = math.hypot(8.0, 3.0 * max(alt, 100.0) / float(rec["camera"]["f_px"]))

        def hav(a, b, c, d):
            p1, p2 = math.radians(a), math.radians(c)
            h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
            return 2 * 6371008.8 * math.asin(math.sqrt(h))
        inl = max(best["inl"], 1)
        rival, agree_c, own, regsd_ok, hs = 0, 0, 0, 0, 0.0
        for r in runs:
            brow = None
            for w in r["wins"]:
                if not w[1] or w[2] is None:
                    continue
                dist = hav(w[2], w[3], lat, lon)
                if dist > 4 * sig:
                    rival = max(rival, w[0])
                if brow is None or w[0] > brow[0]:
                    brow = w
                if r["rank"] == best["rank"] and r["policy"] == "grid" and r["gsd"] == 1.0 and dist <= 2 * sig:
                    own += 1
                    if w[0] == best["inl"]:
                        d_ = abs(np.linalg.det(w[4][:2, :2])) if w[4] is not None else 1.0
                        hs = (abs(math.log(math.sqrt(d_))) if d_ > 0 else 3.0) if w[4] is not None else 0.0
            if brow is not None and hav(brow[2], brow[3], lat, lon) <= 2 * sig:
                if r["rank"] != best["rank"] and r["policy"] == "grid" and r["gsd"] == 1.0:
                    agree_c += 1
                if r["gsd"] != 1.0:
                    regsd_ok = 1
        st = best["stage"]
        bar = self.cfg["accept_thr"] if st in ("top5", "regsd", "two_pass") else self.cfg["fallback_accept_thr"]
        x = [math.log(inl / bar), rival / inl, math.log1p(agree_c), math.log1p(own), hs, regsd_ok, float(st == "fallback"), float(st == "centre"),
             float(st in ("verify", "two_pass")), math.log(max(alt, 50.0))]
        z = M["w"][0] + sum(wi * (xi - m) / s for wi, xi, m, s in zip(M["w"][1:], x, M["mu"], M["sd"]))
        p = 1.0 / (1.0 + math.exp(-z))
        return dict(p=round(p, 4), x=[round(v, 4) for v in x], tau=M["tau"], vetoed=bool(p < M["tau"]), lat=lat, lon=lon)

    def shadow(self, res, tile, shape, rec, qshape):
        """Diagnostics only (config log_shadow): the position this candidate WOULD give, whatever its inlier count, plus the spread of its inliers in the query; never changes an answer."""
        if res.get("H") is None:
            return {}
        try:
            o = self.result(dict(inl=res["inliers"], res=res, tile=tile, shape=shape, rank=0, stage="shadow", policy="grid"), rec, qshape, {}, final=False)
            d = dict(lat=round(o["latitude"], 7), lon=round(o["longitude"], 7))
        except Exception as exc:
            return dict(shadow_err=type(exc).__name__)
        pts = np.asarray(res.get("inlier_pts", []), float)
        if len(pts) >= 3:
            q = pts[:, :2]
            d["spread"] = round(float(np.sqrt(np.prod(q.std(0)) + 1e-9) / np.sqrt(qshape[0] * qshape[1])), 4)
            d["hull"] = round(float(cv2.contourArea(cv2.convexHull(q.astype(np.float32))) / (qshape[0] * qshape[1])), 4)
        return d

    def boresight(self, lat, lon, rec):
        """cfg boresight_deg = [along, cross] (default None = off): a FIXED camera-mount boresight, measured offline by scripts/fit_boresight.py on flights of the SAME camera and
        mounting. The camera-foot answer is moved by -h tan(angle) along the image-up azimuth (yaw + 180 in the ps convention, yaw in the gimbal one) and 90 deg right of it.
        Applied to the ray / camera-foot position only (a PnP answer estimates its own attitude)."""
        b = self.cfg.get("boresight_deg")
        if not b:
            return lat, lon
        az = np.radians((rec["attitude_deg"]["yaw"] + (0.0 if self.cfg.get("oblique_convention") == "gimbal" else 180.0)) % 360.0)
        h = rec["height_agl_m"]
        da, dc = -h * np.tan(np.radians(b[0])), -h * np.tan(np.radians(b[1]))
        return offset_latlon(lat, lon, da * np.sin(az) + dc * np.cos(az), da * np.cos(az) - dc * np.sin(az))

    def map_shift(self, lat, lon):
        """cfg map_shift (default None = off): the supplied map's georeference error measured at preparation time (co-registration to an external reference, e.g.
        tools/c_coreg_block.py against Sentinel-2), removed from every answer. Either [east_m, north_m] (one vector) or a JSON path with
        {"affine": {"lat0", "lon0", "v0": [e, n], "G": [[de/dx, de/dy], [dn/dx, dn/dy]] per km}} and / or {"blocks": [{lat_min, lat_max, lon_min, lon_max, east_m, north_m}]}
        (a block containing the answer wins over the affine field). The offset is map minus truth: content drawn at +v, so the answer moves by -v."""
        ms = self.cfg.get("map_shift")
        if not ms:
            return lat, lon
        if not hasattr(self, "_ms"):
            self._ms = json.load(open(ms)) if isinstance(ms, str) else {"affine": {"lat0": 0.0, "lon0": 0.0, "v0": list(ms), "G": [[0.0, 0.0], [0.0, 0.0]]}}
        v = None
        for b in self._ms.get("blocks", []):
            if b["lat_min"] <= lat < b["lat_max"] and b["lon_min"] <= lon < b["lon_max"]:
                v = (b["east_m"], b["north_m"]); break
        if v is None and "affine" in self._ms:
            a = self._ms["affine"]; mla, mlo = meters_per_deg(a["lat0"]) if a["lat0"] else (0.0, 0.0)
            x, y = (lon - a["lon0"]) * mlo / 1000.0, (lat - a["lat0"]) * mla / 1000.0; G = a["G"]
            v = (a["v0"][0] + G[0][0] * x + G[0][1] * y, a["v0"][1] + G[1][0] * x + G[1][1] * y)
        return offset_latlon(lat, lon, -v[0], -v[1]) if v is not None else (lat, lon)

    def ray_scale(self, H, qshape):
        """height_match (default off): the matched height over the assumed one = the local scale of H (query or rectified window, resized for the assumed height, to a map crop at the same gsd), clipped
        to [0.6, 1.6]; 1.0 when the key is off or H has no usable scale. It scales the camera-foot ray offset only (the matcher, the gates and the ground point are untouched)."""
        if not self.cfg.get("height_match"):
            return 1.0
        return float(np.clip(self.ray_scale_raw(H, qshape), 0.6, 1.6))

    @staticmethod
    def ray_scale_raw(H, qshape):
        try:
            sc = homography_similarity(H, qshape[1], qshape[0])[0]
            return sc if np.isfinite(sc) and sc > 0 else 1.0
        except Exception:  # a diagnostic must never cost an answer
            return 1.0

    def height_variants(self, H, qshape, rec):
        """debug.answer.height_match: the given and the matched height (m) and the raw / clipped scale, logged whether or not height_match is on."""
        raw = self.ray_scale_raw(H, qshape)
        h = float(rec["height_agl_m"])
        return dict(h_given=round(h, 2), h_matched=round(h * float(np.clip(raw, 0.6, 1.6)), 2), ray_scale_raw=round(float(raw), 4))

    _TILT_NOTES = ("tilt_refined", "tilt_refine_error", "tilt_rms3", "tilt_rmsp", "tilt_dem_rejected", "tilt_var")

    def _image_tilt(self, best, rq):
        """3 Dec: per-frame memo of _image_tilt_impl. The emitted proposal and the final answer of a frame are usually the same match, and the
        tilt fit (sub-pixel refinement + DEM PnP, ~0.2 s on a laptop) was solved again for each. A hit needs the very same match result object
        (identity, not id()), the same rectifier object and the same matching gsd; it returns the stored value and re-writes the same height notes,
        so outputs and debug are unchanged. The memo is cleared at the start of every frame (see _pass), so nothing carries between frames."""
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
        """This frame's camera tilt from the image, relative to the IMU (degrees about camera x, y): planar PnP (IPPE, LM-refined, lowest reprojection with the camera above the ground)
        on the RANSAC inliers traced back to the original frame, object points = map crop pixels on the ground plane. None with < 30 inliers or no pose."""
        pts = np.asarray(best["res"].get("inlier_pts", []), float).reshape(-1, 4)
        if len(pts) < 30:
            return None
        th, tw = best["shape"][:2]
        g = ((best["tile"]["lat_max"] - best["tile"]["lat_min"]) * 111320.0 / th) if self.dem is not None else (best.get("g") or self._g or self.cfg["crop_gsd"])
        t_ = best["tile"]; clat, clon = (t_["lat_min"] + t_["lat_max"]) / 2, (t_["lon_min"] + t_["lon_max"]) / 2
        if self.cfg.get("image_tilt_refine"):  # audit 20 Nov: sub-pixel refinement of the coarse (8-px grid) inliers by polarity-invariant oriented-gradient SSD (replay: tilt error 1.11/0.96 -> 0.84/0.68 deg)
            try:
                crop = best.get("gray")  # audit 20 Nov: the matcher's own crop (same pixels); re-reading the 0.5 m map at high altitude cost ~0.7 s
                if crop is None or tuple(crop.shape[:2]) != (th, tw):
                    crop = self._map().crop(clat, clon, tw * g, th * g, g)
                crop = crop if crop.ndim == 2 else crop.mean(-1)
                if crop.shape[:2] != (th, tw):
                    crop = cv2.resize(crop.astype(np.float32), (int(tw), int(th)))
                mr = _refine_matches(_tilt_desc(rq.image), _tilt_desc(crop), pts[:, :2], pts[:, 2:])
                ok_ = np.isfinite(mr[:, 0])
                qp = self.cfg.get("image_tilt_quality_pct")  # audit 20 Nov (default off): keep only the most distinctive refinements (replay: 0.66/0.64 -> 0.54/0.54 deg at the 40th percentile)
                if qp and ok_.sum() > 50:
                    qv = _refine_matches.quality
                    ok_ = ok_ & (qv >= np.percentile(qv[ok_], float(qp)))
                self._hnote["tilt_refined"] = int(ok_.sum())
                if ok_.sum() >= 30:
                    pts = np.c_[pts[ok_, :2], mr[ok_]]
            except Exception as exc:
                self._hnote["tilt_refine_error"] = type(exc).__name__
        obj = np.c_[(th / 2 - pts[:, 3]) * g, (pts[:, 2] - tw / 2) * g, np.zeros(len(pts))]
        img = np.asarray(rq.to_original(pts[:, :2]), np.float64)
        if self.cfg.get("image_tilt_dem") and self.dem is not None:  # audit 20 Nov: the ground points at their GLO-30 heights (3D PnP from the IMU attitude), not on one plane (replay with refinement: 0.66/0.64 deg)
            la = clat + obj[:, 0] / 111320.0; lo = clon + obj[:, 1] / (111320.0 * math.cos(math.radians(clat)))
            if self.cfg.get("image_tilt_dem_dir") and not hasattr(self, "_tilt_dem"):  # test plumbing (default: the same DEM): a separate surface for the tilt PnP, for simulations whose images do not show the simulated relief
                from nadir.dem_height import GroundHeight
                self._tilt_dem = GroundHeight(self.cfg["image_tilt_dem_dir"])
            dem_t = getattr(self, "_tilt_dem", None) or self.dem
            g0 = dem_t.ground(clat, clon)
            gz = None
            if g0 is not None:
                elevations = dem_t.ground_many(la, lo)
                gz = np.where(np.isfinite(elevations), g0 - elevations, 0.0)
            if gz is not None and self.cfg.get("dem_gate_m") and not self.cfg.get("image_tilt_dem_nogate") and max(abs(v) for v in gz) < float(self.cfg["dem_gate_m"]):  # 23 Nov image_tilt_dem_nogate (default off): the tilt PnP keeps the GLO-30 heights whatever the relief
                gz = None  # 21 Nov dem_gate_m: relief across the matched points under the gate = surface noise, keep the planar PnP below
            if gz is not None:
                obj[:, 2] = gz
                Rw0 = rq.R.T; rv0, _ = cv2.Rodrigues(Rw0); tv0 = -Rw0 @ np.array([0.0, 0.0, -float(rq.h)])
                ok3, rv3, tv3 = cv2.solvePnP(obj, img, rq.K, None, rv0, tv0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok3 and self.cfg.get("image_tilt_dem_select"):  # 23 Nov: does the DEM explain the image better than a plane?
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
                            ok3 = False; obj[:, 2] = 0.0; self._hnote["tilt_dem_rejected"] = True   # the plane explains the image better: planar path below
                    except Exception:
                        pass
                if ok3:
                    try:  # 23 Nov: the frame's own tilt variance (deg^2) from the PnP Jacobian, for image_tilt_weight_frame
                        pr_, J_ = cv2.projectPoints(obj, rv3, tv3, rq.K, None); r_ = img - pr_.reshape(-1, 2)
                        s2_ = float((r_ ** 2).sum() / max(2 * len(img) - 6, 1)); C_ = s2_ * np.linalg.inv(J_[:, :6].T @ J_[:, :6])
                        self._hnote["tilt_var"] = float(np.degrees(np.sqrt(max(C_[0, 0] + C_[1, 1], 0))) ** 2 / 2)
                    except Exception:
                        pass
                    return np.degrees(cv2.Rodrigues(rq.R.T @ cv2.Rodrigues(rv3)[0].T)[0].ravel())[:2]
        obj[:, 2] = 0.0  # a failed terrain fit must also fall back to a plane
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
        if self.cfg.get("image_tilt_dem_select"):  # 23 Nov: tilt variance of the planar solve too (image_tilt_weight_frame)
            try:
                pr_, J_ = cv2.projectPoints(obj, bestp[2], bestp[3], rq.K, None); r_ = img - pr_.reshape(-1, 2)
                s2_ = float((r_ ** 2).sum() / max(2 * len(img) - 6, 1)); C_ = s2_ * np.linalg.inv(J_[:, :6].T @ J_[:, :6])
                self._hnote["tilt_var"] = float(np.degrees(np.sqrt(max(C_[0, 0] + C_[1, 1], 0))) ** 2 / 2)
            except Exception:
                pass
        d = np.degrees(cv2.Rodrigues(rq.R.T @ bestp[1].T)[0].ravel())
        return d[:2]

    def result_oblique(self, best, rec, dbg, final):
        """b: the ray-corrected position; c: planar PnP from the inliers (the ray position if it fails). Both are logged."""
        rq = best["rq"] if best.get("rq") is not None else self._rq  # a verify answer carries the rectifier of ITS gsd (a gsd-retry candidate is verified after the engine went back to the primary gsd)
        k = self.ray_scale(best["res"]["H"], (2 * rq.centre[1], 2 * rq.centre[0]))  # height_match: 1.0 unless switched on
        ray = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], k)
        if self.dem is not None and self._dem_ctx is not None and self.cfg.get("dem_ray", True):  # audit 19 Nov: the camera-foot offset scales with the height above the MATCHED ground point
            hg = self._tile_h(ray["ground_lat"], ray["ground_lon"])
            if hg is not None and rq.h > 0:
                k = k * hg / float(rq.h)
                ray = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], k)
        itw = self.cfg.get("image_tilt_weight")
        if getattr(self._tl, "no_tilt", False):  # abstention logging: extra positions (windows, jackknife halves) skip the per-frame tilt fit (cost only)
            itw = None
        if itw:  # audit 19 Nov (default off): fuse this frame's own image tilt (planar PnP, IPPE + LM, on the RANSAC inliers) with the IMU: R = R_imu * rot(w * image-vs-IMU tilt, camera x / y).
            # Replay on 482 real dev2 answers (spatial-fold CV): w = 0.25 in every fold, 0.8075 -> 0.8384. The gain is the camera mount, seen by every frame's own pose. Gated: >= 30 inliers, |tilt diff| <= 5 deg.
            try:
                d_img = self._image_tilt(best, rq)
                if self.cfg.get("image_tilt_const") is not None:  # audit 20 Nov diagnostic (default off): a constant in place of this frame's measurement (constant-only control)
                    d_img = None if d_img is None else np.asarray(self.cfg["image_tilt_const"], float)
                elif self.cfg.get("image_tilt_table"):  # audit 20 Nov diagnostic (default off): another frame's measurement (shuffle control), {frame name: [x, y] or null}
                    if not hasattr(self, "_tilt_table"):
                        self._tilt_table = json.load(open(self.cfg["image_tilt_table"]))
                    v = self._tilt_table.get(str(rec.get("name")))
                    d_img = None if (d_img is None or v is None) else np.asarray(v, float)
                self._hnote["image_tilt_deg"] = None if d_img is None else [round(float(v), 3) for v in d_img]
                hi_m = self.cfg.get("image_tilt_high_m")  # audit 20 Nov (default off): a different weight above this height (image tilt precision falls with altitude relative to the IMU)
                if hi_m and float(rq.h) >= float(hi_m) and self.cfg.get("image_tilt_weight_high") is not None:
                    itw = float(self.cfg["image_tilt_weight_high"])
                wf = self.cfg.get("image_tilt_weight_frame")  # 23 Nov (default off): {"bands": [350, 1000, 1500], "s_imu": [...4], "cal": [...4]}: w = s_imu^2 / (s_imu^2 + cal * tilt_var)
                if wf and self._hnote.get("tilt_var") is not None:
                    bi = sum(float(rq.h) >= b_ for b_ in wf["bands"]); si = float(wf["s_imu"][bi]); itw = si * si / (si * si + float(wf["cal"][bi]) * float(self._hnote["tilt_var"]))
                    self._hnote["image_tilt_w"] = round(itw, 3)
                if d_img is not None and float(np.hypot(*d_img)) <= float(self.cfg.get("image_tilt_max_deg") or 5.0):
                    Rf = rq.R @ cv2.Rodrigues(np.radians([float(itw) * d_img[0], float(itw) * d_img[1], 0.0]))[0]
                    r3 = Rf[:, 2]; ne_f = rq.h * r3[:2] / r3[2]; ne_0 = np.asarray(rq.axis_ne, float)
                    lat_, lon_ = offset_latlon(ray["lat"], ray["lon"], -(ne_f[1] - ne_0[1]) * k, -(ne_f[0] - ne_0[0]) * k)
                    ray = dict(ray, lat=float(lat_), lon=float(lon_))
                    self._hnote["image_tilt_used"] = True
            except Exception as exc:  # a diagnostic-grade correction must never cost the frame its answer
                self._hnote["image_tilt_error"] = type(exc).__name__
        scm = self.cfg.get("scale_consistency_max")
        if scm:  # audit 19 Nov (default off): the matched scale disagrees with the height used by more than scm (real dev2 / d1: 0 / 3 frames above 0.2): the height is wrong (bad or missing take-off elevation, hills); take the camera-foot height from the image scale
            raw = self.ray_scale_raw(best["res"]["H"], (2 * rq.centre[1], 2 * rq.centre[0]))
            self._hnote["scale_raw"] = round(float(raw), 4)
            if abs(raw - 1.0) > float(scm):
                k = k * float(np.clip(raw, 0.6, 1.6))
                ray = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], k)
                self._hnote["image_height_used"] = True
        thr = self.cfg.get("rot_turn_min_deg")
        rot_log = None
        if thr:   # audit 19 Nov (default off): compass-failure guard: a homography rotation beyond the noise ceiling (dev2: |rot| > 7 deg on 1 of 489 frames) means the heading is off; turn the camera-foot offset by it
            try:
                rot = float(homography_similarity(best["res"]["H"], 2 * rq.centre[0], 2 * rq.centre[1])[1])
            except Exception:
                rot = 0.0
            roll_ = (float(rec["attitude_deg"]["roll"]) + 180.0) % 360.0 - 180.0 if rec.get("attitude_deg") else 0.0
            rot_d = rot - float(self.cfg.get("rot_roll_slope") or 0.0) * roll_  # audit 19 Nov (default 0): the matched rotation carries ~ -0.16 deg per deg of roll (dev2, not a heading error); detrend it
            gate_roll = self.cfg.get("rot_guard_max_roll")  # audit 19 Nov (default off): no compass guard beyond this bank angle (the roll-coupled rotation reaches 7 deg near 30-35 deg of bank)
            fire = bool(np.isfinite(rot_d) and abs(rot_d) > float(thr) and not (gate_roll and abs(roll_) > float(gate_roll)))
            rot_log = dict(rot_deg=round(rot, 2), rot_detrended=round(float(rot_d), 2), roll=round(roll_, 1), turned=fire)
            if fire:
                rot = rot_d
                ray = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], k, rot)
        tilt = float(np.degrees(np.arccos(np.clip(rq.R[2, 2], -1.0, 1.0))))  # camera optical axis vs NED down (rq.R = camera -> NED)
        can_use_pnp = self.cfg["oblique"] == "c" or tilt >= (self.cfg.get("pnp_min_tilt_deg") or 1e9)
        pnp = None
        if final or can_use_pnp:
            try:
                crop_gsd = ((best["tile"]["lat_max"] - best["tile"]["lat_min"]) * 111320.0 / best["shape"][0]
                            if self.dem is not None else (best.get("g") or self._g or self.cfg["crop_gsd"]))
                pnp = OB.position_pnp(best["res"].get("inlier_pts", []), rq, best["tile"], best["shape"], crop_gsd)
            except Exception:
                pass
        use = pnp if can_use_pnp and pnp is not None else ray
        lat, lon = (use["lat"], use["lon"]) if use is pnp else self.boresight(use["lat"], use["lon"], rec)
        lat, lon = self.map_shift(lat, lon)
        out = dict(status="matched", latitude=lat, longitude=lon, confidence=float(best["inl"]))
        if final:
            hm = self.height_variants(best["res"]["H"], (2 * rq.centre[1], 2 * rq.centre[0]), rec)
            if hm is not None:  # the position under the given and the matched height, whichever one is reported
                given = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], 1.0)
                matched = OB.position_ray(best["res"]["H"], rq, best["tile"], best["shape"], hm["ray_scale_raw"])
                hm["ray_given"] = {c: given[c] for c in ("lat", "lon")}
                hm["ray_matched"] = {c: matched[c] for c in ("lat", "lon")}
            out["debug"] = dict(dbg, answer=dict(rank=best["rank"], stage=best["stage"], policy=best["policy"], inliers=best["inl"], height_match=dict(applied=bool(self.cfg.get("height_match")), ray_scale=round(k, 4), **(hm or {})), ray=ray, pnp=pnp, pnp_fallback=pnp is None, tilt_deg=round(tilt, 2), rot_guard=rot_log, height_notes=dict(self._hnote, hmult=self._hmult), used="pnp" if use is pnp else "ray",
                                                valid_fraction=rq.valid_fraction, ground_lat=ray["ground_lat"], ground_lon=ray["ground_lon"]))
        return out

    def pnp(self, best, rec):
        """Planar PnP (IPPE) from the RANSAC inliers at this frame's matching gsd, or None."""
        cam = rec["camera"]
        fov = 2 * np.degrees(np.arctan(cam["width"] / 2 / cam["f_px"]))
        heading = (rec["attitude_deg"]["yaw"] + 180.0) % 360.0
        g = self._g or self.cfg["crop_gsd"]
        pre = uav_position.Preprocess((cam["width"], cam["height"]), self._h_eff(rec), heading, g, fov)
        return uav_position.planar_pnp(best["res"].get("inlier_pts", []), best["tile"], best["shape"], g, rec, pre)

    def result(self, best, rec, qshape, dbg, final=False):
        out = self._result(best, rec, qshape, dbg, final)
        k = self.cfg.get("boresight_k")
        if k and out.get("status") == "matched":  # a constant angular bias of the attitude: the position error is (k_fwd, k_right) x height_agl in the image-up frame; subtract it
            a = np.radians((rec["attitude_deg"]["yaw"] + 180.0) % 360.0)
            h = rec["height_agl_m"]
            n = k[0] * h * np.cos(a) - k[1] * h * np.sin(a)
            e = k[0] * h * np.sin(a) + k[1] * h * np.cos(a)
            out["latitude"], out["longitude"] = offset_latlon(out["latitude"], out["longitude"], -e, -n)
        return out

    def _result(self, best, rec, qshape, dbg, final=False):
        if self.cfg.get("oblique") in ("b", "c"):
            return self.result_oblique(best, rec, dbg, final)
        mode = self.cfg["position"]  # camera_foot (alias camera) | pnp | centre
        pos = uav_position.uav_position(best["res"]["H"], qshape, best["tile"], best["shape"], rec, "centre" if mode == "centre" else "camera", self.ray_scale(best["res"]["H"], qshape))
        pnp, pnp_err = None, None
        if mode == "pnp" or (final and not self.cfg.get("oblique")):
            try:  # the planar-PnP estimate: the answer under position = pnp, otherwise logged only; a diagnostic must never cost an answer
                pnp = self.pnp(best, rec)
            except Exception as exc:
                pnp_err = {"error": type(exc).__name__}
        lat, lon = (pnp["lat"], pnp["lon"]) if mode == "pnp" and pnp is not None else self.boresight(pos["lat"], pos["lon"], rec)  # no pose: the camera-foot position
        lat, lon = self.map_shift(lat, lon)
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
