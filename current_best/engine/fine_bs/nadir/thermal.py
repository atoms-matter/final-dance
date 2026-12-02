"""Thermal-UAV (SCC-Loc, HF FloralHercules/Thermal-UAV) access, written against the real files in data/raw/thermal_uav/.

Layout (symlinks into the downloaded dataset):
  metadata/test_Thermal.json          list of dicts: name, lat, lon, abs_height, rel_height, pitch, yaw, roll, cam_size,
                                      focal_len, width, height, fov, TargetLatitude, TargetLongitude
  images/<scene folder>/Thermal/*.JPG 1280x1024 grey thermal images; folder = <place>_300_ortho_<day|night>
  reference_map/changsha/ref.tif      RGB satellite GeoTIFF, WGS84 / UTM zone 49N (EPSG:32649), 0.3 m/px, uncompressed strips
- lat/lon = drone position; pitch is always -90 (nadir), so it is also the image centre. yaw = heading in degrees.
- abs_height is constant within a flight while rel_height varies by ~100 m, so rel_height looks like height above ground
  (terrain-following, abs - rel = ground elevation 12-137 m). This is inferred, not documented.
- fov = 35.4 deg = horizontal FOV: 1280 / (2 tan(17.7 deg)) = 2005 px focal length.
- The reference map is on the UTM grid, so its rows are rotated ~0.9 deg from true north at this longitude;
  ThermalMap.crop() corrects that.
"""
import json
import os

# GDAL >= 3.10 caps libtiff allocations per dataset from its estimate of usable RAM; inside a SLURM job (and possibly a memory-limited container) the estimate is tiny and every
# tile read of the original satellite tif fails (StretchedSatMap: the 0.3 m crops of the frames whose matching gsd is under crop_gsd silently became engine errors). Lift the cap.
os.environ.setdefault("GTIFF_MAX_CUMULATED_MEM_USAGE", str(8 << 30))

import cv2
import numpy as np
import tifffile
import zarr

from nadir.geo import offset_latlon

IMG_PREFIX = "Thermal-UAV/test/changsha/"
_A, _F, _K0, _E0 = 6378137.0, 1 / 298.257223563, 0.9996, 500000.0  # WGS84
_LON0 = float(os.environ.get("NADIR_UTM_LON0", 111.0))  # UTM central meridian: zone 49N (111, Changsha) unless NADIR_UTM_LON0 says otherwise (-105 = zone 13N, the P4 validation region)
_N0 = 10000000.0 if os.environ.get("NADIR_UTM_SOUTH") == "1" else 0.0  # best-ship's 8 Nov fix: southern zones (EPSG 327xx) have a 10,000 km false northing


def check_zone(epsg, lon0=None):
    """The map's EPSG (WGS84 UTM 326zz / 327zz) must match the central meridian and hemisphere this module projects with (NADIR_UTM_LON0,
    NADIR_UTM_SOUTH); a mismatch gives silently wrong map bounds (empty prior windows), so fail loudly."""
    lon0 = _LON0 if lon0 is None else lon0
    if epsg and (32701 <= epsg <= 32760) != (_N0 > 0):
        raise ValueError(f"reference map is EPSG:{epsg} but NADIR_UTM_SOUTH = {os.environ.get('NADIR_UTM_SOUTH')}: set it to 1 for 327xx, else 0")
    if epsg and 32701 <= epsg <= 32760:
        epsg -= 100
    if epsg and 32601 <= epsg <= 32660 and abs((epsg - 32600) * 6 - 183 - lon0) > 1e-6:
        raise ValueError(f"reference map is EPSG:{epsg} (central meridian {(epsg - 32600) * 6 - 183}) but NADIR_UTM_LON0 = {lon0}: set NADIR_UTM_LON0={(epsg - 32600) * 6 - 183}")


def map_epsg(tags):
    """ProjectedCSTypeGeoKey (3072) of a GeoTIFF's GeoKeyDirectoryTag, or None."""
    if "GeoKeyDirectoryTag" not in tags:
        return None
    k = list(tags["GeoKeyDirectoryTag"].value)
    for i in range(4, 4 + 4 * k[3], 4):
        if k[i] == 3072:
            return k[i + 3]
    return None


def region_of(scene):
    """'city1_300_ortho_day' -> 'thermal_city1' (day and night share the place and the reference map)."""
    return "thermal_" + scene.split("_")[0]


def load_test(root):
    """Metadata rows of the test split + 'scene' (folder name) and 'path' (image file under root/images)."""
    with open(os.path.join(root, "metadata", "test_Thermal.json")) as f:
        rows = json.load(f)
    for r in rows:
        rel = r["name"].split(IMG_PREFIX)[1]
        r["scene"], r["path"] = rel.split("/")[0], os.path.join(root, "images", rel)
    return rows


def latlon_to_utm(lat, lon):
    """WGS84 lat/lon (deg, arrays ok) -> (easting, northing) in UTM zone 49N (Krueger series, sub-mm accuracy)."""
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
    """Inverse of latlon_to_utm (Newton with a numerical Jacobian; scalars or arrays; accurate to well below 1 mm)."""
    E, N = np.asarray(E, float), np.asarray(N, float)
    lat0 = (N.mean() - _N0) / 110950.0 if lat0 is None else lat0  # northern-hemisphere start from the northing (was fixed at Changsha)
    lon0 = _LON0 if lon0 is None else lon0
    lat, lon, d = np.full(E.shape, lat0), np.full(E.shape, lon0), 1e-6
    for _ in range(iters):
        e0, n0 = latlon_to_utm(lat, lon)
        e1, n1 = latlon_to_utm(lat + d, lon)
        e2, n2 = latlon_to_utm(lat, lon + d)
        a, b, c, e = (e1 - e0) / d, (e2 - e0) / d, (n1 - n0) / d, (n2 - n0) / d  # d(E,N)/d(lat,lon) = [[a, b], [c, e]]
        det = a * e - b * c
        r1, r2 = E - e0, N - n0
        lat, lon = lat + (e * r1 - b * r2) / det, lon + (-c * r1 + a * r2) / det
    return lat, lon


class ThermalMap:
    """Windowed reader for the Thermal-UAV reference tif (never loads the whole 3.4 GB map)."""

    def __init__(self, root, name="changsha"):
        t = tifffile.TiffFile(os.path.join(root, "reference_map", name, "ref.tif"))
        tags = t.pages[0].tags
        check_zone(map_epsg(tags))
        self.res_x, self.res_y = tags["ModelPixelScaleTag"].value[:2]
        self.x0, self.y0 = tags["ModelTiepointTag"].value[3:5]  # UTM easting/northing of the top-left corner
        self.z = zarr.open(tifffile.imread(os.path.join(root, "reference_map", name, "ref.tif"), aszarr=True), mode="r")
        self.h, self.w = self.z.shape[:2]
        # lat/lon bounding box of the (UTM-aligned) map, so build_tiles.cut() can treat this like a visloc.SatMap
        la, lo = utm_to_latlon([self.x0, self.x0 + self.w * self.res_x] * 2, [self.y0] * 2 + [self.y0 - self.h * self.res_y] * 2)
        self.lat_min, self.lat_max, self.lon_min, self.lon_max = float(la.min()), float(la.max()), float(lo.min()), float(lo.max())
        self.pyr = self._load_pyramid(name)

    def _load_pyramid(self, name):
        """Crop pyramid (env NADIR_CROP_PYRAMID = a folder from tools/v2/build_crop_pyramid.py; default off): uncompressed grey copies of this map at
        2^k x its gsd (k = 1, 2, ...). A crop at matching gsd g reads the level just finer than g instead of decompressing and shrinking every
        native pixel under it: at 2 km altitude ~49 M native pixels per crop become ~1-2 M. Used only if the folder's meta matches this map
        (name, shape, gsd, corner). -> {k: array} ({} = off)."""
        d = os.environ.get("NADIR_CROP_PYRAMID")
        if not d:
            return {}
        import json as _json
        mp = os.path.join(d, name, "meta.json")
        if not os.path.exists(mp):
            return {}
        m = _json.load(open(mp))
        if (list(m["shape"]) != [self.h, self.w] or abs(m["res"][0] - self.res_x) > 1e-9 or abs(m["res"][1] - self.res_y) > 1e-9
                or abs(m["x0"] - self.x0) > 1e-6 or abs(m["y0"] - self.y0) > 1e-6):
            return {}
        return {int(k): np.load(os.path.join(d, name, f"L{k}.npy"), mmap_mode="r") for k in m["levels"]}

    def contains(self, lat, lon):
        E, N = latlon_to_utm(lat, lon)
        return 0 <= (E - self.x0) / self.res_x < self.w and 0 <= (self.y0 - N) / self.res_y < self.h

    def crop(self, lat, lon, width_m, height_m, gsd):
        """North-up (true north) RGB crop centred on (lat, lon), width_m x height_m, resampled to `gsd` m/px.
        Parts outside the map are black."""
        W, H = round(width_m / gsd), round(height_m / gsd)
        e = (np.arange(W) + 0.5 - W / 2) * gsd
        nn = (H / 2 - np.arange(H) - 0.5) * gsd
        la, lo = offset_latlon(lat, lon, e[None, :], nn[:, None])
        E, N = latlon_to_utm(la, lo)
        k = 0
        pyr = getattr(self, "pyr", None) or {}     # subclasses with their own __init__ (StretchedSatMap) have none
        if pyr:    # crop pyramid: the coarsest level whose gsd is still <= the wanted gsd
            while (k + 1) in pyr and self.res_x * 2 ** (k + 1) <= gsd + 1e-9:
                k += 1
        rx, ry = self.res_x * 2 ** k, self.res_y * 2 ** k
        Z = pyr[k] if k else self.z
        h_, w_ = Z.shape[:2]
        col, row = (E - self.x0) / rx - 0.5, (self.y0 - N) / ry - 0.5  # float pixel coords in the map (level k: pixel centres of 2^k x 2^k native blocks)
        c0, c1 = max(int(np.floor(col.min())) - 2, 0), min(int(np.ceil(col.max())) + 3, w_)
        r0, r1 = max(int(np.floor(row.min())) - 2, 0), min(int(np.ceil(row.max())) + 3, h_)
        if c1 <= c0 or r1 <= r0:
            return np.zeros((H, W, 3), np.uint8)
        win = np.asarray(Z[r0:r1, c0:c1])
        sx, sy = max(gsd / rx, 1.0), max(gsd / ry, 1.0)  # block-average first when shrinking (no aliasing)
        small = cv2.resize(win, (max(round(win.shape[1] / sx), 1), max(round(win.shape[0] / sy), 1)), interpolation=cv2.INTER_AREA)
        fx, fy = small.shape[1] / win.shape[1], small.shape[0] / win.shape[0]
        mx = ((col - c0 + 0.5) * fx - 0.5).astype(np.float32)
        my = ((row - r0 + 0.5) * fy - 0.5).astype(np.float32)
        return cv2.remap(small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class StretchedSatMap(ThermalMap):
    """ThermalMap over the ORIGINAL multi-band satellite tif (uint16, bands 1-3 = R, G, B): windows are read on demand and stretched to uint8 with the common (lo, hi) of nadir.d1.build_rgb_reference,
    pixel for pixel what its 8-bit copy holds at the native gsd (0 = nodata, valid pixels 1..255). No copy on disk."""

    def __init__(self, tif, lo, hi, bands=None, render=None):
        import rasterio
        self.ds = rasterio.open(tif)
        self.render = render or {}  # {"pan": True, "gamma": g, "invert": b}: one grey channel = mean of the bands, replicated to 3
        self.bands = list(bands) if bands else ([1, 2, 3] if self.ds.count >= 3 else [1, 1, 1])  # which tif bands feed the 3 output channels (default R, G, B; a single-band pan tif is read as grey x3, as Cartosat-3 delivers it)
        if self.render.get("pan"):
            self.lo, self.hi = float(lo), float(hi)
        elif bands:  # per-band stretch: lo / hi are one value per output channel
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


def camera_fields(row):
    """Per-query camera record of a Thermal-UAV metadata row, as the queries json carries it (the manifest of the revised PS supplies the same fields):
    native intrinsics (horizontal FOV over the native width; principal point = image centre in OpenCV integer-centre pixels; no distortion is given),
    the body attitude for the geometry in the PS mount convention (nadir.position.CAMERA_TO_BODY: image DOWN = body forward; here image UP = heading, so the body yaw is heading + 180;
    the camera is gimbal-stabilised and nadir: pitch = roll = 0), and the two heights kept apart:
    height_takeoff_m scores (sigma), height_agl_m is the geometry's. Flat ground at take-off height is assumed for now, so both are rel_height."""
    w, h = float(row["width"]), float(row["height"])
    return dict(camera=dict(width=int(w), height=int(h), f_px=float(w / 2 / np.tan(np.radians(row["fov"]) / 2)), cx=(w - 1) / 2, cy=(h - 1) / 2, dist=None),
                attitude_deg=dict(yaw=float((row["yaw"] + 180.0) % 360.0), pitch=0.0, roll=0.0),
                height_takeoff_m=float(row["rel_height"]), height_agl_m=float(row["rel_height"]))
