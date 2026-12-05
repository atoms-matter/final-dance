from dataclasses import dataclass

import numpy as np

from nadir import position as P
from nadir import rectification as RT
from nadir.geo import offset_latlon, px_to_latlon

W_PX, H_PX = 1280, 1024
F_PX = 2001.0577474459521


@dataclass(frozen=True)
class Convention:
    yaw_offset_deg: float = 0.0
    depression: str = "abs_pitch"
    kind: str = "gimbal"


def camera():
    return dict(width=W_PX, height=H_PX, f_px=F_PX, cx=(W_PX - 1) / 2, cy=(H_PX - 1) / 2, dist=None)


def camera_matrix(cam=None):
    cam = cam or camera()
    return np.array([[cam["f_px"], 0, cam["cx"]], [0, cam["f_px"], cam["cy"]], [0, 0, 1.0]])


def depression_deg(pitch, conv):
    return abs(pitch) if conv.depression == "abs_pitch" else 90.0 - abs(pitch)


def camera_to_ned(rec, conv):
    att = rec["attitude_deg"]
    if conv.kind == "ps":
        return P.camera_to_ned(att["yaw"] + conv.yaw_offset_deg, att["pitch"], att["roll"])
    t = np.radians(depression_deg(att["pitch"], conv))
    s, c = np.sin(t), np.cos(t)
    base = np.array([[0, -s, c], [1, 0, 0], [0, c, s]])
    return P.body_to_ned(att["yaw"] + conv.yaw_offset_deg, 0, 0) @ base


def centre_px(cam=None):
    cam = cam or camera()
    return np.array([cam["cx"], cam["cy"]])


def optical_ne(rec, conv):
    r = camera_to_ned(rec, conv)[:, 2]
    return rec["height_agl_m"] * r[:2] / r[2]


class Rectified:

    def __init__(self, native, rec, conv, gsd, shape):
        self.rec, self.conv, self.gsd = rec, conv, gsd
        self.K, self.R, self.h = camera_matrix(rec["camera"]), camera_to_ned(rec, conv), rec["height_agl_m"]
        self.axis_ne = optical_ne(rec, conv)
        self.image, self.valid, self.meta = RT.rectify_window(native, self.K, rec["camera"].get("dist"), self.R, self.h, gsd, self.axis_ne, shape)
        self.valid_fraction = self.meta["valid_fraction"]
        self.centre, _ = RT.original_pixel_to_rectified(centre_px(rec["camera"]), self.K, rec["camera"].get("dist"), self.R, self.h, self.meta)

    def to_original(self, pts):
        return RT.rectified_pixels_to_original(np.asarray(pts, float).reshape(-1, 2), self.meta, self.K, self.rec["camera"].get("dist"), self.R, self.h)


def position_ray(H, rq, tile, tshape, ray_scale=1.0, ray_rot_deg=0.0):
    p = np.asarray(H, float) @ np.r_[rq.centre, 1.0]
    glat, glon = px_to_latlon(p[0] / p[2], p[1] / p[2], tile, tshape[1], tshape[0])
    n, e = -rq.axis_ne * ray_scale
    if ray_rot_deg:
        c_, s_ = np.cos(np.radians(ray_rot_deg)), np.sin(np.radians(ray_rot_deg)); n, e = n * c_ - e * s_, n * s_ + e * c_
    lat, lon = offset_latlon(glat, glon, e, n)
    return dict(lat=float(lat), lon=float(lon), ground_lat=float(glat), ground_lon=float(glon), offset_n=float(n), offset_e=float(e))


def position_pnp(inlier_pts, rq, tile, tshape, crop_gsd, max_attitude_error_deg=15.0):
    pts = np.asarray(inlier_pts, float)
    if len(pts) < 6:
        return None
    th, tw = tshape
    obj = np.c_[(th / 2 - pts[:, 3]) * crop_gsd, (pts[:, 2] - tw / 2) * crop_gsd, np.zeros(len(pts))]
    res = [v for v in P.planar_position(obj, rq.to_original(pts[:, :2]), rq.K, rq.rec["camera"].get("dist"), rq.R) if v["camera_position"][2] < 0]
    if not res:
        return None
    attitude_error_deg = float(np.degrees(res[0]["attitude_error_rad"]))
    if attitude_error_deg > max_attitude_error_deg:
        return None
    c = res[0]["camera_position"]
    clat, clon = (tile["lat_min"] + tile["lat_max"]) / 2, (tile["lon_min"] + tile["lon_max"]) / 2
    lat, lon = offset_latlon(clat, clon, c[1], c[0])
    return dict(lat=float(lat), lon=float(lon), height_m=float(-c[2]), reprojection_px=float(res[0]["reprojection_px"]),
                attitude_error_deg=attitude_error_deg, n_candidates=len(res))
