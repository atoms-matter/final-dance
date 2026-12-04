"""Reads the satellite map in windows. Every ranker takes its map pixels from here, so all see the same stretch."""
import hashlib
import math
import os
import threading

import numpy as np


def with_overviews(path, folder):
    """A virtual copy of the map in `folder`, with reduced-size copies (overviews) beside it, so coarse levels stop re-reading full-resolution pixels.
    Kept away from the map on purpose: GDAL uses a .ovr beside a map on every read, which would change results with the option off."""
    import rasterio
    import rasterio.shutil
    from rasterio.enums import Resampling
    path = os.path.abspath(path)
    vrt = os.path.join(folder, hashlib.sha256(path.encode()).hexdigest()[:16] + ".vrt")
    if not os.path.exists(vrt + ".ovr"):      # shortcut: a build killed halfway leaves a broken .ovr, delete the folder and rerun
        os.makedirs(folder, exist_ok=True)
        rasterio.shutil.copy(path, vrt, driver="VRT")
        with rasterio.open(vrt, "r+") as s:
            s.build_overviews([2, 4, 8, 16, 32], Resampling.average)
    return vrt


def local_grid(v, ok, b, ov_m, lo, hi, block_m=1000.0, ring=1, min_spread=0.33, min_px=50):
    """Local 1-99 % stretch (off by default): one lo / hi per block_m square, from the overview pixels of that block and `ring` blocks around it.
    A block whose spread is under min_spread x the map-wide spread gets that spread (water, haze: no noise blown up to full contrast); a block
    with under min_px valid pixels takes the map-wide values. v, ok: pan overview and its valid mask; b: map bounds; ov_m: metres per
    overview pixel. -> dict (json-ready) for window()."""
    k = max(1, int(round(block_m / ov_m)))
    gh, gw = -(-v.shape[0] // k), -(-v.shape[1] // k)
    LO, HI = np.full((gh, gw), lo, np.float64), np.full((gh, gw), hi, np.float64)
    for i in range(gh):
        for j in range(gw):
            sl = np.s_[max(0, (i - ring) * k):(i + ring + 1) * k, max(0, (j - ring) * k):(j + ring + 1) * k]
            x = v[sl][ok[sl]]
            if len(x) >= min_px:
                a, z = np.percentile(x, (1, 99))
                LO[i, j], HI[i, j] = a, max(z, a + min_spread * (hi - lo))
    return dict(x0=b.left, y0=b.top, step=k * ov_m, lo=LO.tolist(), hi=HI.tolist(), block_m=block_m, ring=ring, min_spread=min_spread)


def _weights(t, n):
    """Bilinear weights (len(t), n) of positions t (grid units, node i at i) on n nodes, clamped at the ends."""
    t = np.clip(t, 0, n - 1)
    i0 = np.minimum(np.floor(t).astype(int), max(n - 2, 0))
    f = t - i0
    w = np.zeros((len(t), n))
    w[np.arange(len(t)), i0] += 1 - f
    w[np.arange(len(t)), np.minimum(i0 + 1, n - 1)] += f
    return w


def _pan_overview_percentiles(overview):
    """Compute NumPy's linear percentiles of the nonzero uint16 samples."""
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
    """Scene read by windows as one simulated pan band (or RGB), with one 1-99 % stretch from an overview (or a local one, `local`)."""

    def __init__(self, path, view="pan", rgb=(1, 2, 3), weights=None, overviews=None, local=None):
        """overviews: a folder to keep map overviews in; None (default) reads the map as it is. local: local_grid's settings (dict) to
        also make a local stretch (self.local), pan view only; None = map-wide only."""
        from rasterio.enums import Resampling
        if overviews:
            path = with_overviews(path, overviews)
        self.path, self.view, self.rgb, self._s = str(path), view, rgb, {}
        s = self.src()
        self.w = np.asarray(weights, np.float32)[:, None, None] if weights is not None else None
        self.bands = list(rgb) if view == "rgb" else list(range(1, s.count + 1))
        ov = s.read(self.bands, out_shape=(len(self.bands), max(1, s.height // 32), max(1, s.width // 32)), resampling=Resampling.average)
        if view == "pan" and s.count == 1 and ov.dtype == np.uint16 and weights is None and local is None:
            self.lo, self.hi = _pan_overview_percentiles(ov)
            self.local = None
        else:
            ov = ov.astype(np.float32)
            ok = ov.min(0) > 0
            if view == "pan":
                pan = self.mix(ov)[0]
                self.lo, self.hi = np.percentile(pan[ok], (1, 99))
                self.local = local_grid(pan, ok, s.bounds, abs(s.res[0]) * s.height / ov.shape[1], float(self.lo), float(self.hi),
                                        **local) if local is not None else None
            else:
                self.lo, self.hi = np.percentile(ov[:, ok], 1, axis=1)[:, None, None], np.percentile(ov[:, ok], 99, axis=1)[:, None, None]
        self.b, self.crs, self.res = s.bounds, s.crs, abs(s.res[0])

    def mix(self, a):
        return (a.mean(0, keepdims=True) if self.w is None else (a * self.w).sum(0, keepdims=True) / self.w.sum())

    def src(self):
        """This process's and this thread's handle: a rasterio dataset must not be shared between threads, and the fine stage reads crops in the background."""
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
        if self.view == "pan":
            a = self.mix(a)
        lo, hi = self.lo, self.hi
        if getattr(self, "local", None) and self.view == "pan":
            g = self.local
            t = (np.arange(px) + 0.5) * mpp / g["step"] - 0.5
            LO, HI = np.asarray(g["lo"]), np.asarray(g["hi"])
            wy, wx = _weights((g["y0"] - y_top) / g["step"] + t, LO.shape[0]), _weights((x_left - g["x0"]) / g["step"] + t, LO.shape[1])
            lo, hi = (wy @ LO @ wx.T)[None], (wy @ HI @ wx.T)[None]
        a = np.clip((a - lo) / np.maximum(hi - lo, 1e-6) * 255, 0, 255) * valid
        return a.astype(np.uint8), valid

