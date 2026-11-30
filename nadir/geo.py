"""Geodesy + tile pixel helpers.

Pixel convention everywhere: continuous coordinates, (0, 0) is the top-left
CORNER of the image, the image spans [0, w] x [0, h]; the centre is (w/2, h/2).
Tile pixel y grows southwards: y = 0 <-> lat_max, y = h <-> lat_min.
"""
import numpy as np

EARTH_R = 6371008.8


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def geodesic_m(lat1, lon1, lat2, lon2):
    """WGS84 geodesic distance in metres (pyproj.Geod, the official scoring's error); scalars or arrays (broadcast). Non-finite inputs give nan."""
    from pyproj import Geod
    a = np.broadcast_arrays(*(np.asarray(x, float) for x in (lat1, lon1, lat2, lon2)))
    ok = np.all([np.isfinite(x) for x in a], axis=0)
    out = np.full(a[0].shape, np.nan)
    if ok.any():
        out[ok] = Geod(ellps="WGS84").inv(a[1][ok], a[0][ok], a[3][ok], a[2][ok])[2]
    return out if out.ndim else float(out)


def meters_per_deg(lat):
    """(metres per degree latitude, metres per degree longitude) at `lat` (WGS84 series)."""
    p = np.radians(lat)
    m_lat = 111132.92 - 559.82 * np.cos(2 * p) + 1.175 * np.cos(4 * p)
    m_lon = 111412.84 * np.cos(p) - 93.5 * np.cos(3 * p)
    return m_lat, m_lon


def offset_latlon(lat, lon, east_m, north_m):
    m_lat, m_lon = meters_per_deg(lat)
    return lat + north_m / m_lat, lon + east_m / m_lon


def random_point_within(lat, lon, radius_m, rng):
    """Uniform in a disc of radius_m around (lat, lon)."""
    r = radius_m * np.sqrt(rng.uniform())
    th = rng.uniform(0, 2 * np.pi)
    return offset_latlon(lat, lon, r * np.cos(th), r * np.sin(th))


def latlon_to_px(lat, lon, b, w, h):
    """b = dict with lat_min/lat_max/lon_min/lon_max; returns (x, y) in a w x h tile."""
    x = (lon - b["lon_min"]) / (b["lon_max"] - b["lon_min"]) * w
    y = (b["lat_max"] - lat) / (b["lat_max"] - b["lat_min"]) * h
    return x, y


def px_to_latlon(x, y, b, w, h):
    lon = b["lon_min"] + x / w * (b["lon_max"] - b["lon_min"])
    lat = b["lat_max"] - y / h * (b["lat_max"] - b["lat_min"])
    return lat, lon


def dist_to_bounds_m(lat, lon, lat_min, lat_max, lon_min, lon_max):
    """Distance (m) from a point to the nearest point of a box (0 inside). Vectorised over the box arrays."""
    clat = np.clip(lat, lat_min, lat_max)
    clon = np.clip(lon, lon_min, lon_max)
    return haversine_m(lat, lon, clat, clon)


DET_RANGE = (0.2, 5.0)  # queries and tiles are both north-up at the same m/px, so a plausible H has area scale ~1


def local_jacobian(H, qw, qh):
    """(2x2 Jacobian of the query->tile map of H at the query centre, w of the centre's image); H normalised by H[2,2]. The area scale there is det J."""
    H = np.asarray(H, np.float64)
    H = H / H[2, 2]
    x, y, s = H @ np.array([qw / 2, qh / 2, 1.0])
    J = np.array([[H[0, 0] - H[2, 0] * x / s, H[0, 1] - H[2, 1] * x / s], [H[1, 0] - H[2, 0] * y / s, H[1, 1] - H[2, 1] * y / s]]) / s
    return J, s


def homography_ok(H, qw, qh, tw, th, det_range=DET_RANGE):
    """Sanity check of a query->tile homography H (3x3): finite; the LOCAL area scale at the query centre (det of the Jacobian of the projective map there,
    not of H's 2x2 part, which a perspective term of 1e-3 moves by 10x) within det_range and positive (a negative one is a flip); the query footprint
    (projected corners) a convex quadrilateral in front of the camera; the projected query centre inside the tile [0, tw] x [0, th]."""
    H = np.asarray(H, np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        return False
    H = H / H[2, 2]
    pts = np.array([[0, 0, 1], [qw, 0, 1], [qw, qh, 1], [0, qh, 1], [qw / 2, qh / 2, 1]], np.float64) @ H.T
    if (pts[:, 2] <= 0).any():
        return False
    J, _ = local_jacobian(H, qw, qh)
    if not det_range[0] <= np.linalg.det(J) <= det_range[1]:
        return False
    xy = pts[:, :2] / pts[:, 2:]
    edges = np.roll(xy[:4], -1, axis=0) - xy[:4]
    cross = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    if not (cross > 0).all() and not (cross < 0).all():
        return False
    return bool(0 <= xy[4, 0] <= tw and 0 <= xy[4, 1] <= th)
