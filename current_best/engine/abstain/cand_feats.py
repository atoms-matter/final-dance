"""Per-candidate signals for the abstention layer, computed from one matched crop (logging only; they never change an answer).
Moved from MVP_Orin MVP_abstention fine/stages.py and fine/minima.py, so the full_v hook (nadirx/fine.py) computes them the same way."""
import math

import cv2
import numpy as np


def elongation(pts):
    """sqrt(smaller / larger eigenvalue) of the inlier spread in the photo: near 0 = the inliers lie along a line (a road, a canal)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 4)
    if len(pts) < 3:
        return None
    ev = np.linalg.eigvalsh(np.cov(pts[:, :2].T))
    return float(np.sqrt(max(ev[0], 0.0) / max(ev[1], 1e-9)))


def res_p90(H, pts):
    """90th percentile of the inliers' reprojection residuals (crop px): the worst-case fit error."""
    pts = np.asarray(pts, np.float64).reshape(-1, 4)
    if H is None or len(pts) < 3:
        return None
    pr = cv2.perspectiveTransform(pts[:, :2].reshape(-1, 1, 2), np.asarray(H, np.float64)).reshape(-1, 2)
    return float(np.percentile(np.hypot(*(pr - pts[:, 2:]).T), 90))


def magsac_support(H, mk0, mk1, sigma_max=3.0):
    """log1p of the MAGSAC-style support of H over every match: sum of erfc(r / (sqrt 2 sigma_max)), residual r in crop px. Unlike the
    inlier count it rewards tight fits and gives matches near the threshold partial credit (Nadir's abstention model's definition)."""
    mk0, mk1 = np.asarray(mk0, np.float64).reshape(-1, 2), np.asarray(mk1, np.float64).reshape(-1, 2)
    if H is None or not len(mk0):
        return None
    p = np.hstack([mk0, np.ones((len(mk0), 1))]) @ np.asarray(H, np.float64).T
    ok = np.abs(p[:, 2]) > 1e-9
    if not ok.any():
        return 0.0
    r = np.linalg.norm(p[ok, :2] / p[ok, 2:] - mk1[ok], axis=1)
    return float(np.log1p(sum(math.erfc(x / (math.sqrt(2.0) * sigma_max)) for x in r)))


def half_fits(pts, k=5, seed=42):
    """Homographies refit on k random halves of the inliers (the jackknife: a placement held up by a few points moves a lot); [] if fewer
    than 16 inliers."""
    pts = np.asarray(pts, np.float64).reshape(-1, 4)
    if k <= 0 or len(pts) < 16:
        return []
    rng, out = np.random.default_rng(seed), []
    for _ in range(k):
        s = pts[rng.permutation(len(pts))[:len(pts) // 2]]
        H, _ = cv2.findHomography(s[:, :2].reshape(-1, 1, 2), s[:, 2:].reshape(-1, 1, 2), 0)
        if H is not None:
            out.append(H)
    return out


def metres(ll, ref):
    """(east, north) metres of lat/lon ll from ref (local flat approximation, fine over a few km)."""
    return ((ll[1] - ref[1]) * 111320.0 * math.cos(math.radians(ref[0])), (ll[0] - ref[0]) * 111320.0)


def spread_m(lls):
    """Largest distance (m) of a set of lat/lon positions from their mean; None with fewer than 2."""
    if len(lls) < 2:
        return None
    ref = np.mean(np.asarray(lls, np.float64), axis=0)
    return float(max(math.hypot(*metres(p, ref)) for p in lls))
