import numpy as np

from nadir import position as P
from nadir.geo import offset_latlon, px_to_latlon


def camera_matrix(cam):
    return np.array([[cam["f_px"], 0, cam["cx"]], [0, cam["f_px"], cam["cy"]], [0, 0, 1.0]])


def ground_point(H, qshape, tile, tshape):
    qh, qw = qshape
    p = np.asarray(H, float) @ np.array([qw / 2, qh / 2, 1.0])
    return px_to_latlon(p[0] / p[2], p[1] / p[2], tile, tshape[1], tshape[0])


def uav_position(H, qshape, tile, tshape, rec, mode="camera", ray_scale=1.0):
    glat, glon = ground_point(H, qshape, tile, tshape)
    if mode == "camera_foot":
        mode = "camera"
    if mode == "centre":
        return dict(lat=float(glat), lon=float(glon), ground_lat=float(glat), ground_lon=float(glon), offset_n=0.0, offset_e=0.0)
    if mode != "camera":
        raise ValueError(f"mode {mode!r}")
    cam, att = rec["camera"], rec["attitude_deg"]
    centre_px = ((cam["width"] - 1) / 2, (cam["height"] - 1) / 2)
    n, e = P.camera_xy_from_ground([0.0, 0.0], centre_px, camera_matrix(cam), cam.get("dist"), att["yaw"], att["pitch"], att["roll"], rec["height_agl_m"])
    n, e = n * ray_scale, e * ray_scale
    lat, lon = offset_latlon(glat, glon, e, n)
    return dict(lat=float(lat), lon=float(lon), ground_lat=float(glat), ground_lon=float(glon), offset_n=float(n), offset_e=float(e))


class Preprocess:

    def __init__(self, orig_wh, agl_m, heading_deg, gsd, fov_deg):
        import cv2
        w, h = orig_wh
        scale = 2 * agl_m * np.tan(np.radians(fov_deg) / 2) / w / gsd
        rw, rh = round(w * scale), round(h * scale)
        self.sx, self.sy = rw / w, rh / h
        M = cv2.getRotationMatrix2D((rw / 2, rh / 2), -heading_deg, 1.0)
        nw, nh = int(rh * abs(M[0, 1]) + rw * abs(M[0, 0])), int(rh * abs(M[0, 0]) + rw * abs(M[0, 1]))
        M[0, 2] += nw / 2 - rw / 2
        M[1, 2] += nh / 2 - rh / 2
        self.M, self.shape = M, (nh, nw)
        self.Minv = cv2.invertAffineTransform(M)

    def to_pre(self, pts):
        p = np.asarray(pts, float).reshape(-1, 2)
        p1 = np.c_[(p[:, 0] + 0.5) * self.sx - 0.5, (p[:, 1] + 0.5) * self.sy - 0.5]
        return p1 @ self.M[:, :2].T + self.M[:, 2]

    def to_orig(self, pts):
        p = np.asarray(pts, float).reshape(-1, 2) @ self.Minv[:, :2].T + self.Minv[:, 2]
        return np.c_[(p[:, 0] + 0.5) / self.sx - 0.5, (p[:, 1] + 0.5) / self.sy - 0.5]
