import math
import os
import threading

import numpy as np


def _pan_overview_percentiles(overview):
    pixels = overview.ravel()
    block = 1 << 20
    counts = np.zeros(1 << 16, dtype=np.int64)
    for start in range(0, pixels.size, block):
        counts += np.bincount(pixels[start:start + block], minlength=counts.size)
    counts[0] = 0
    cumulative = counts.cumsum()
    if cumulative[-1] == 0:
        raise ValueError("reference map has no valid sampled PAN pixels")

    ranks = np.array([0.01, 0.99]) * (cumulative[-1] - 1)
    floor = np.floor(ranks)
    lower = np.searchsorted(cumulative, floor.astype(np.int64), side="right")
    upper = np.searchsorted(cumulative, np.ceil(ranks).astype(np.int64), side="right")
    fraction = ranks - floor
    span = upper - lower
    return np.where(fraction < 0.5, lower + span * fraction, upper - span * (1 - fraction))


class Pan:

    def __init__(self, path):
        from rasterio.enums import Resampling
        self.path, self._s = str(path), {}
        s = self.src()
        self.bands = list(range(1, s.count + 1))
        ov = s.read(self.bands, out_shape=(len(self.bands), max(1, s.height // 32), max(1, s.width // 32)), resampling=Resampling.average)
        if s.count == 1 and ov.dtype == np.uint16:
            self.lo, self.hi = _pan_overview_percentiles(ov)
        else:
            ov = ov.astype(np.float32)
            ok = ov.min(0) > 0
            pan = self.mix(ov)[0]
            self.lo, self.hi = np.percentile(pan[ok], (1, 99))
        self.b, self.crs, self.res = s.bounds, s.crs, abs(s.res[0])

    def mix(self, a):
        return a.mean(0, keepdims=True)

    def src(self):
        import rasterio
        k = (os.getpid(), threading.get_ident())
        if k not in self._s:
            self._s[k] = rasterio.open(self.path)
        return self._s[k]

    def __getstate__(self):
        return {**self.__dict__, "_s": {}}

    def to_map(self, lat, lon):
        from rasterio.warp import transform
        x, y = transform("EPSG:4326", self.crs, list(lon), list(lat))
        return np.asarray(x), np.asarray(y)

    def north_az(self, lat, lon):
        x, y = self.to_map([lat, lat + 100 / 111_320], [lon, lon])
        return math.degrees(math.atan2(x[1] - x[0], y[1] - y[0]))

    def window(self, x_left, y_top, px, mpp):
        import rasterio
        from rasterio.enums import Resampling
        s = self.src()
        r, c = s.index(x_left, y_top, op=float)
        n = px * mpp / self.res
        a = s.read(self.bands, window=rasterio.windows.Window(c, r, n, n), out_shape=(len(self.bands), px, px), boundless=True, fill_value=0, resampling=Resampling.average).astype(np.float32)
        valid = a.min(0) > 0
        a = self.mix(a)
        lo, hi = self.lo, self.hi
        a = np.clip((a - lo) / np.maximum(hi - lo, 1e-6) * 255, 0, 255) * valid
        return a.astype(np.uint8), valid
