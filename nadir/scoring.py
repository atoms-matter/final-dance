"""Challenge scoring and threshold sweep.

Official (default): per query sigma = sqrt(8^2 + (3 * GSD)^2) m, GSD = max(h, 100) / f (h = altitude above take-off in m, f = the query's NATIVE focal length in px,
from its camera record). Error (WGS84 geodesic, nadir.geo.geodesic_m) <= 1 sigma +10, <= 2 sigma +6, <= 4 sigma +3, <= 8 sigma 0, > 8 sigma -20, no match 0 (a boundary takes
the better band); accuracy score = points / (10 x queries). A query without a finite sigma (a missing focal length / height) is an ERROR, never scored with other bands.
Legacy (evaluate.py --legacy, set LEGACY = True): <100 m +8, 100-250 +4, 250-500 +2, > 500 -4 (EO queries have no focal length: they need --legacy).
"""
import numpy as np

LEGACY = False
BANDS = ("<=1s", "<=2s", "<=4s", "<=8s", ">8s")


def sigma_m(h_takeoff_m, f_px):
    """sigma (m) from the altitude above take-off (min 100 m) and the native focal length in px; both are required and must be finite (f > 0)."""
    h, f = np.broadcast_arrays(np.asarray(h_takeoff_m, float), np.asarray(f_px, float))
    if not np.isfinite(h).all() or not np.isfinite(f).all() or np.any(f <= 0):
        raise ValueError("official scoring needs a finite altitude above take-off and native focal length (px) for every query")
    return np.sqrt(8.0 ** 2 + (3 * np.maximum(h, 100.0) / f) ** 2)


def query_sigma(v):
    """sigma of a query record: height_takeoff_m and camera.f_px (nadir.thermal.camera_fields). A record without them raises (no fallback to the legacy bands)."""
    try:
        return float(sigma_m(v["height_takeoff_m"], v["camera"]["f_px"]))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"query record without height_takeoff_m / camera.f_px: official scoring cannot run ({exc!r})") from exc


def official_points(err_m, sigma):
    e, s = np.asarray(err_m, float), np.asarray(sigma, float)
    return np.where(e <= s, 10, np.where(e <= 2 * s, 6, np.where(e <= 4 * s, 3, np.where(e <= 8 * s, 0, -20))))


def band(err_m, sigma):
    """index into BANDS (0..4) of each error."""
    e, s = np.asarray(err_m, float), np.asarray(sigma, float)
    return np.where(e <= s, 0, np.where(e <= 2 * s, 1, np.where(e <= 4 * s, 2, np.where(e <= 8 * s, 3, 4))))


def ps_points(err_m):
    """Legacy: <100 m: +8, 100-250: +4, 250-500: +2, >500: -4. (Boundaries: <100, <=250, <=500.)"""
    e = np.asarray(err_m, float)
    return np.where(e < 100, 8, np.where(e <= 250, 4, np.where(e <= 500, 2, -4)))


def points(err_m, sigma=None):
    """Points of each error: the official bands, or (LEGACY) the old ones. The official bands need a finite sigma for every error: a missing one raises."""
    e = np.asarray(err_m, float)
    if LEGACY:
        return ps_points(e)
    if sigma is None:
        raise ValueError("official scoring needs sigma (native focal length) for every query; use --legacy for queries without one (EO)")
    s = np.broadcast_to(np.asarray(sigma, float), e.shape)
    if not np.isfinite(s).all():
        raise ValueError("official scoring: non-finite sigma (missing focal length / altitude)")
    return official_points(e, s)


def summarize(err, conf, thr, n_total=None, sigma=None):
    """err: metres (nan = no prediction); conf: confidence; sigma: per-query sigma (m) for the official scoring. Answer iff prediction valid and conf >= thr.
    ps_score(_per_query) = points (per query); accuracy = points / (10 x queries); n_<band> = answered queries per band (official); pct_lt100 etc. are legacy bands."""
    err, conf = np.asarray(err, float), np.asarray(conf, float)
    n = len(err) if n_total is None else n_total
    ans = np.isfinite(err) & (conf >= thr)
    pts = np.where(ans, points(np.where(ans, err, 0), sigma), 0)
    e = err[ans]
    out = dict(
        n_queries=n, ps_score=int(pts.sum()), ps_score_per_query=float(pts.sum() / max(n, 1)), accuracy=float(pts.sum() / (10 * max(n, 1))),
        pct_lt100=100 * float((e < 100).sum() / max(n, 1)),
        pct_lt250=100 * float((e < 250).sum() / max(n, 1)),
        pct_lt500=100 * float((e < 500).sum() / max(n, 1)),
        availability=float(ans.sum() / max(n, 1)),
        median_error_m=float(np.median(e)) if len(e) else float("nan"),
    )
    if sigma is not None and not LEGACY:
        b = band(e, np.broadcast_to(np.asarray(sigma, float), err.shape)[ans])
        out.update({f"n{k}": int((b == i).sum()) for i, k in enumerate(BANDS)})
    return out


def sweep(err, conf, sigma=None):
    """Try every observed confidence value (and 0); returns (best_threshold, [(thr, ps), ...]). Ties -> lowest threshold."""
    err, conf = np.asarray(err, float), np.asarray(conf, float)
    valid = np.isfinite(err)
    thrs = sorted(set(conf[valid].tolist()) | {0.0})
    curve = [(t, summarize(err, conf, t, sigma=sigma)["ps_score"]) for t in thrs]
    best = max(curve, key=lambda x: (x[1], -x[0]))[0]
    return best, curve
