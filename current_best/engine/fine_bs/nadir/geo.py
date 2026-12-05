import numpy as np

EARTH_R = 6371008.8


def geodesic_m(lat1, lon1, lat2, lon2):
    from pyproj import Geod
    a = np.broadcast_arrays(*(np.asarray(x, float) for x in (lat1, lon1, lat2, lon2)))
    ok = np.all([np.isfinite(x) for x in a], axis=0)
    out = np.full(a[0].shape, np.nan)
    if ok.any():
        out[ok] = Geod(ellps="WGS84").inv(a[1][ok], a[0][ok], a[3][ok], a[2][ok])[2]
    return out if out.ndim else float(out)


def meters_per_deg(lat):
    p = np.radians(lat)
    m_lat = 111132.92 - 559.82 * np.cos(2 * p) + 1.175 * np.cos(4 * p)
    m_lon = 111412.84 * np.cos(p) - 93.5 * np.cos(3 * p)
    return m_lat, m_lon


def offset_latlon(lat, lon, east_m, north_m):
    m_lat, m_lon = meters_per_deg(lat)
    return lat + north_m / m_lat, lon + east_m / m_lon


def px_to_latlon(x, y, b, w, h):
    lon = b["lon_min"] + x / w * (b["lon_max"] - b["lon_min"])
    lat = b["lat_max"] - y / h * (b["lat_max"] - b["lat_min"])
    return lat, lon


DET_RANGE = (0.2, 5.0)


def local_jacobian(H, qw, qh):
    H = np.asarray(H, np.float64)
    H = H / H[2, 2]
    x, y, s = H @ np.array([qw / 2, qh / 2, 1.0])
    J = np.array([[H[0, 0] - H[2, 0] * x / s, H[0, 1] - H[2, 1] * x / s], [H[1, 0] - H[2, 0] * y / s, H[1, 1] - H[2, 1] * y / s]]) / s
    return J, s


def homography_ok(H, qw, qh, tw, th, det_range=DET_RANGE):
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
