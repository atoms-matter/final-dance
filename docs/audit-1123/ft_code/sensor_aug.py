"""Sensor-character augmentation of a native thermal frame (21 Nov 2026, user request): radial vignette + blur, fitted so the MEDIAN image statistics of
augmented training frames match dev2's real frames (corner-minus-centre brightness -1.745 SD, Laplacian / SD 0.392; imstats.py). Only image statistics of
dev2 are used, never its labels or scores. Strengths come from env, per source: HIF_SENSOR_AUG_HYTES / HIF_SENSOR_AUG_TUAV = "v0,s0" (unset = off).
  vignette: f *= 1 - v * r^2 (r^2 = 1 at the corners), v ~ U(0, 2 v0);  blur: Gaussian sigma ~ U(0, 2 s0) px (skipped under 0.05)."""
import os
import numpy as np, cv2


def params(src):
    v = os.environ.get("HIF_SENSOR_AUG_" + src.upper())
    return tuple(float(x) for x in v.split(",")) if v else None


def apply(f, rng, v0, s0, valid=None):
    """f: float32 frame in [0, 1] (native camera geometry). Returns the augmented frame (same range, clipped)."""
    h, w = f.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = (((xx - (w - 1) / 2) / ((w - 1) / 2)) ** 2 + ((yy - (h - 1) / 2) / ((h - 1) / 2)) ** 2) / 2.0
    v = rng.uniform(0.0, 2.0 * v0) if v0 > 0 else 0.0
    g = f * (1.0 - v * r2)
    s = rng.uniform(0.0, 2.0 * s0) if s0 > 0 else 0.0
    if s > 0.05:
        g = cv2.GaussianBlur(g, (0, 0), s)
    g = np.clip(g, 0.0, 1.0)
    return np.where(valid, g, f) if valid is not None else g
