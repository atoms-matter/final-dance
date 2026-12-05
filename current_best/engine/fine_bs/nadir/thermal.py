import os

os.environ.setdefault("GTIFF_MAX_CUMULATED_MEM_USAGE", str(8 << 30))

import cv2
import numpy as np
import tifffile
import zarr

from nadir.geo import offset_latlon

_A, _F, _K0, _E0 = 6378137.0, 1 / 298.257223563, 0.9996, 500000.0
_LON0 = float(os.environ.get("NADIR_UTM_LON0", 111.0))
_N0 = 10000000.0 if os.environ.get("NADIR_UTM_SOUTH") == "1" else 0.0


def check_zone(epsg, lon0=None):
    lon0 = _LON0 if lon0 is None else lon0
    if epsg and (32701 <= epsg <= 32760) != (_N0 > 0):
        raise ValueError(f"reference map is EPSG:{epsg} but NADIR_UTM_SOUTH = {os.environ.get('NADIR_UTM_SOUTH')}: set it to 1 for 327xx, else 0")
    if epsg and 32701 <= epsg <= 32760:
        epsg -= 100
    if epsg and 32601 <= epsg <= 32660 and abs((epsg - 32600) * 6 - 183 - lon0) > 1e-6:
        raise ValueError(f"reference map is EPSG:{epsg} (central meridian {(epsg - 32600) * 6 - 183}) but NADIR_UTM_LON0 = {lon0}: set NADIR_UTM_LON0={(epsg - 32600) * 6 - 183}")


def map_epsg(tags):
    if "GeoKeyDirectoryTag" not in tags:
        return None
    k = list(tags["GeoKeyDirectoryTag"].value)
    for i in range(4, 4 + 4 * k[3], 4):
        if k[i] == 3072:
            return k[i + 3]
    return None


def latlon_to_utm(lat, lon):
    n = _F / (2 - _F)
    A = _A / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    al = [n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16, 13 * n ** 2 / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240]
    p, dl = np.radians(lat), np.radians(np.asarray(lon) - _LON0)
    c = 2 * np.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(p)) - c * np.arctanh(c * np.sin(p)))
    xi, eta = np.arctan2(t, np.cos(dl)), np.arctanh(np.sin(dl) / np.sqrt(1 + t ** 2))
    E = _E0 + _K0 * A * (eta + sum(a * np.cos(2 * (j + 1) * xi) * np.sinh(2 * (j + 1) * eta) for j, a in enumerate(al)))
    N = _N0 + _K0 * A * (xi + sum(a * np.sin(2 * (j + 1) * xi) * np.cosh(2 * (j + 1) * eta) for j, a in enumerate(al)))
    return E, N


def utm_to_latlon(E, N, lat0=None, lon0=None, iters=6):
    E, N = np.asarray(E, float), np.asarray(N, float)
    lat0 = (N.mean() - _N0) / 110950.0 if lat0 is None else lat0
    lon0 = _LON0 if lon0 is None else lon0
    lat, lon, d = np.full(E.shape, lat0), np.full(E.shape, lon0), 1e-6
    for _ in range(iters):
        e0, n0 = latlon_to_utm(lat, lon)
        e1, n1 = latlon_to_utm(lat + d, lon)
        e2, n2 = latlon_to_utm(lat, lon + d)
        a, b, c, e = (e1 - e0) / d, (e2 - e0) / d, (n1 - n0) / d, (n2 - n0) / d
        det = a * e - b * c
        r1, r2 = E - e0, N - n0
        lat, lon = lat + (e * r1 - b * r2) / det, lon + (-c * r1 + a * r2) / det
    return lat, lon


class ThermalMap:

    def __init__(self, root, name="changsha"):
        t = tifffile.TiffFile(os.path.join(root, "reference_map", name, "ref.tif"))
        tags = t.pages[0].tags
        check_zone(map_epsg(tags))
        self.res_x, self.res_y = tags["ModelPixelScaleTag"].value[:2]
        self.x0, self.y0 = tags["ModelTiepointTag"].value[3:5]
        self.z = zarr.open(tifffile.imread(os.path.join(root, "reference_map", name, "ref.tif"), aszarr=True), mode="r")
        self.h, self.w = self.z.shape[:2]
        la, lo = utm_to_latlon([self.x0, self.x0 + self.w * self.res_x] * 2, [self.y0] * 2 + [self.y0 - self.h * self.res_y] * 2)
        self.lat_min, self.lat_max, self.lon_min, self.lon_max = float(la.min()), float(la.max()), float(lo.min()), float(lo.max())

    def contains(self, lat, lon):
        E, N = latlon_to_utm(lat, lon)
        return 0 <= (E - self.x0) / self.res_x < self.w and 0 <= (self.y0 - N) / self.res_y < self.h

    def crop(self, lat, lon, width_m, height_m, gsd):
        W, H = round(width_m / gsd), round(height_m / gsd)
        e = (np.arange(W) + 0.5 - W / 2) * gsd
        nn = (H / 2 - np.arange(H) - 0.5) * gsd
        la, lo = offset_latlon(lat, lon, e[None, :], nn[:, None])
        E, N = latlon_to_utm(la, lo)
        rx, ry = self.res_x, self.res_y
        Z = self.z
        h_, w_ = Z.shape[:2]
        col, row = (E - self.x0) / rx - 0.5, (self.y0 - N) / ry - 0.5
        c0, c1 = max(int(np.floor(col.min())) - 2, 0), min(int(np.ceil(col.max())) + 3, w_)
        r0, r1 = max(int(np.floor(row.min())) - 2, 0), min(int(np.ceil(row.max())) + 3, h_)
        if c1 <= c0 or r1 <= r0:
            return np.zeros((H, W, 3), np.uint8)
        win = np.asarray(Z[r0:r1, c0:c1])
        sx, sy = max(gsd / rx, 1.0), max(gsd / ry, 1.0)
        small = cv2.resize(win, (max(round(win.shape[1] / sx), 1), max(round(win.shape[0] / sy), 1)), interpolation=cv2.INTER_AREA)
        fx, fy = small.shape[1] / win.shape[1], small.shape[0] / win.shape[0]
        mx = ((col - c0 + 0.5) * fx - 0.5).astype(np.float32)
        my = ((row - r0 + 0.5) * fy - 0.5).astype(np.float32)
        return cv2.remap(small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class StretchedSatMap(ThermalMap):

    def __init__(self, tif, lo, hi, bands=None, render=None):
        import rasterio
        self.ds = rasterio.open(tif)
        self.render = render or {}
        self.bands = list(bands) if bands else ([1, 2, 3] if self.ds.count >= 3 else [1, 1, 1])
        if self.render.get("pan"):
            self.lo, self.hi = float(lo), float(hi)
        elif bands:
            self.lo = np.asarray(lo, np.float32).reshape(3, 1, 1); self.hi = np.asarray(hi, np.float32).reshape(3, 1, 1)
        else:
            self.lo, self.hi = float(lo), float(hi)
        self.res_x, self.res_y = self.ds.res
        self.x0, self.y0 = self.ds.bounds.left, self.ds.bounds.top
        self.h, self.w = self.ds.height, self.ds.width
        self.z = self
        self.shape = (self.h, self.w, 3)
        la, lo_ = utm_to_latlon([self.x0, self.x0 + self.w * self.res_x] * 2, [self.y0] * 2 + [self.y0 - self.h * self.res_y] * 2)
        self.lat_min, self.lat_max, self.lon_min, self.lon_max = float(la.min()), float(la.max()), float(lo_.min()), float(lo_.max())

    def __getitem__(self, idx):
        from rasterio.windows import Window
        rs, cs = idx
        r0, r1, c0, c1 = rs.start or 0, rs.stop, cs.start or 0, cs.stop
        a = self.ds.read(self.bands, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
        valid = a.min(0) > 0
        if self.render.get("pan"):
            t = np.clip((a.mean(0) - self.lo) / (self.hi - self.lo), 0, 1) ** float(self.render.get("gamma", 1.0))
            t = 1 - t if self.render.get("invert") else t
            u = np.repeat((np.clip(t * 254 + 1, 1, 255).astype(np.uint8) * valid)[None], 3, 0)
            return np.moveaxis(u, 0, -1)
        u = np.clip((a - self.lo) / (self.hi - self.lo) * 254 + 1, 1, 255).astype(np.uint8) * valid
        return np.moveaxis(u, 0, -1)
