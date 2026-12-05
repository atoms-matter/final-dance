import cv2
import numpy as np


def camera_of(row):
    K = np.array([[row["cam_fx"], 0, row["cam_cx"]], [0, row["cam_fy"], row["cam_cy"]], [0, 0, 1.0]])
    return K, np.array([row["cam_k1"], row["cam_k2"], row["cam_p1"], row["cam_p2"], row["cam_k3"]])


def undistort(img, K, dist):
    Kn = K.copy()
    Kn[0, 0] = Kn[1, 1] = (K[0, 0] + K[1, 1]) / 2
    return cv2.undistort(img, K, dist, None, Kn), Kn


def band_indexes(ds):
    return [1, 2, 3] if ds.count >= 3 else [1, 1, 1]


def _pan_percentiles(src, height, width, percentiles, repeat):
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    bins = np.iinfo(src.dtypes[0]).max + 1
    counts = np.zeros(bins, dtype=np.int64)
    block = max(1, min(height, (1 << 20) // width))
    for start in range(0, height, block):
        n = min(block, height - start)
        top = start * src.height / height
        bottom = (start + n) * src.height / height
        values = src.read(1, window=Window(0, top, src.width, bottom-top),
                          out_shape=(n, width), resampling=Resampling.average)
        counts += np.bincount(values.ravel(), minlength=bins)
    counts[0] = 0
    cumulative = np.cumsum(counts) * repeat
    if cumulative[-1] == 0:
        raise ValueError("reference map has no valid sampled PAN pixels")
    ranks = np.asarray(percentiles) / 100.0 * (cumulative[-1] - 1)
    lower = np.searchsorted(cumulative, np.floor(ranks).astype(np.int64), side="right")
    upper = np.searchsorted(cumulative, np.ceil(ranks).astype(np.int64), side="right")
    return tuple(lower + (upper-lower) * (ranks-np.floor(ranks)))


def stretch_limits(src, overview=16, lo_pct=1.0, hi_pct=99.5):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(src) as s:
        height, width = max(1, s.height // overview), max(1, s.width // overview)
        if s.count == 1 and s.dtypes[0] in ("uint8", "uint16"):
            return _pan_percentiles(s, height, width, (lo_pct, hi_pct), repeat=3)
        a = s.read(band_indexes(s), out_shape=(3, height, width), resampling=Resampling.average).astype(np.float32)
    v = a[:, a.min(0) > 0]
    return float(np.percentile(v, lo_pct)), float(np.percentile(v, hi_pct))
