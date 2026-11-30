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

import cv2
import numpy as np
import tifffile
import zarr

from nadir.geo import offset_latlon

IMG_PREFIX = "Thermal-UAV/test/changsha/"
_A, _F, _K0, _E0 = 6378137.0, 1 / 298.257223563, 0.9996, 500000.0  # WGS84
_LON0 = float(os.environ.get("NADIR_UTM_LON0", 111.0))  # UTM central meridian: zone 49N (111, Changsha) unless NADIR_UTM_LON0 says otherwise (-105 = zone 13N, the P4 validation region)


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
    N = _K0 * A * (xi + sum(a * np.sin(2 * (j + 1) * xi) * np.cosh(2 * (j + 1) * eta) for j, a in enumerate(al)))
    return E, N


def utm_to_latlon(E, N, lat0=None, lon0=None, iters=6):
    """Inverse of latlon_to_utm (Newton with a numerical Jacobian; scalars or arrays; accurate to well below 1 mm)."""
    E, N = np.asarray(E, float), np.asarray(N, float)
    lat0 = N.mean() / 110950.0 if lat0 is None else lat0  # northern-hemisphere start from the northing (was fixed at Changsha)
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
        self.res_x, self.res_y = tags["ModelPixelScaleTag"].value[:2]
        self.x0, self.y0 = tags["ModelTiepointTag"].value[3:5]  # UTM easting/northing of the top-left corner
        self.z = zarr.open(tifffile.imread(os.path.join(root, "reference_map", name, "ref.tif"), aszarr=True), mode="r")
        self.h, self.w = self.z.shape[:2]
        # lat/lon bounding box of the (UTM-aligned) map, so build_tiles.cut() can treat this like a visloc.SatMap
        la, lo = utm_to_latlon([self.x0, self.x0 + self.w * self.res_x] * 2, [self.y0] * 2 + [self.y0 - self.h * self.res_y] * 2)
        self.lat_min, self.lat_max, self.lon_min, self.lon_max = float(la.min()), float(la.max()), float(lo.min()), float(lo.max())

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
        col, row = (E - self.x0) / self.res_x - 0.5, (self.y0 - N) / self.res_y - 0.5  # float pixel coords in the map
        c0, c1 = max(int(np.floor(col.min())) - 2, 0), min(int(np.ceil(col.max())) + 3, self.w)
        r0, r1 = max(int(np.floor(row.min())) - 2, 0), min(int(np.ceil(row.max())) + 3, self.h)
        if c1 <= c0 or r1 <= r0:
            return np.zeros((H, W, 3), np.uint8)
        win = np.asarray(self.z[r0:r1, c0:c1])
        sx, sy = max(gsd / self.res_x, 1.0), max(gsd / self.res_y, 1.0)  # block-average first when shrinking (no aliasing)
        small = cv2.resize(win, (max(round(win.shape[1] / sx), 1), max(round(win.shape[0] / sy), 1)), interpolation=cv2.INTER_AREA)
        fx, fy = small.shape[1] / win.shape[1], small.shape[0] / win.shape[0]
        mx = ((col - c0 + 0.5) * fx - 0.5).astype(np.float32)
        my = ((row - r0 + 0.5) * fy - 0.5).astype(np.float32)
        return cv2.remap(small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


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
