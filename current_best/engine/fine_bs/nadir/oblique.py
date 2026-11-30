"""Thermal-Oblique (ScalLoc, gs://stars-data-team/datasets/thermal-oblique): the oblique camera model, the rectified query and the two oblique position outputs.

The camera is the Thermal-UAV one (DJI M4T thermal, 12 mm, 1280 x 1024, f = 2001.06 px, centre principal point, no distortion given): the CSV has no intrinsics, they are ASSUMED from the
ScalLoc configuration (configuration.py VGGT_FIXED_SOURCE_INTRINSICS) and the Thermal-UAV metadata. CSV fields: lat, lon (the drone), rel_height (above take-off, constant within a flight),
pitch (DJI: 0 = horizon, -90 = nadir; here -27 .. -40), roll (always 0), yaw (azimuth of the image UP direction, clockwise from north, per the ScalLoc geometry: ground point = camera +
range * (sin yaw, cos yaw)), TargetLatitude/Longitude (all zero). Height is assumed to be height above ground (flat ground), like Thermal-UAV.

Gimbal convention (Ideaforge oblique_experiment.gimbal_camera_to_ned): OpenCV camera -> NED, heading frame (north = image-up direction) tilted down by the depression angle. The two
conventions the calibration decides (scripts/oblique_calibrate.py): the yaw offset added to the CSV yaw and how the pitch gives the depression below the horizon.
"""
from dataclasses import dataclass

import numpy as np

from nadir import position as P
from nadir import rectification as RT
from nadir.geo import offset_latlon, px_to_latlon

W_PX, H_PX = 1280, 1024
F_PX = 2001.0577474459521  # 12 mm focal length over the 9.83 mm sensor diagonal at 1280 x 1024 (ScalLoc); the Thermal-UAV 35.4 deg HFOV gives 2005.4


@dataclass(frozen=True)
class Convention:
    yaw_offset_deg: float = 0.0  # added to the CSV yaw: the azimuth of the image-up direction
    depression: str = "abs_pitch"  # "abs_pitch": the camera looks |pitch| below the horizon (DJI, -90 = nadir); "complement": 90 - |pitch|
    kind: str = "gimbal"  # "gimbal": the CSV yaw / pitch above (roll 0); "ps": the revised-PS body attitude (nadir.position.camera_to_ned: yaw, pitch, roll, pitch = roll = 0 is nadir, image up = yaw + 180), as the d1 dev data


def camera():
    return dict(width=W_PX, height=H_PX, f_px=F_PX, cx=(W_PX - 1) / 2, cy=(H_PX - 1) / 2, dist=None)


def camera_matrix(cam=None):
    cam = cam or camera()
    return np.array([[cam["f_px"], 0, cam["cx"]], [0, cam["f_px"], cam["cy"]], [0, 0, 1.0]])


def depression_deg(pitch, conv):
    return abs(pitch) if conv.depression == "abs_pitch" else 90.0 - abs(pitch)


def camera_to_ned(rec, conv):
    """Camera -> NED rotation of a record (attitude_deg yaw / pitch from the CSV, roll is 0): optical axis = (cos t, 0, sin t) in the heading frame (forward, right, down)."""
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
    """(north, east) metres of the ground point under the optical axis, from the camera's vertical foot (flat ground, height_agl_m)."""
    r = camera_to_ned(rec, conv)[:, 2]
    return rec["height_agl_m"] * r[:2] / r[2]


def record(row, name, prior=None):
    """A manifest row of the engine from one Thermal_info.csv row (raw CSV attitude: the convention is the engine's config, not the data's)."""
    return dict(name=name, camera=camera(), attitude_deg=dict(yaw=float(row["yaw"]), pitch=float(row["pitch"]), roll=float(row["roll"])),
                height_takeoff_m=float(row["rel_height"]), height_agl_m=float(row["rel_height"]), **({} if prior is None else dict(prior_lat=prior[0], prior_lon=prior[1])))


class Rectified:
    """A north-up rectified window of an oblique frame at `gsd` m/px, centred on the optical-axis ground point: .image (uint8), .valid_fraction and the pixel maps back to the original frame
    (`to_original`) and of the original image centre into the window (`centre`)."""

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
    """The UAV position of a homography (rectified window -> map crop): the optical-axis ground point through H, minus the ray offset (the camera's vertical foot is height / tan(depression)
    behind it along the heading). dict(lat, lon, ground_lat, ground_lon, offset_n, offset_e)."""
    p = np.asarray(H, float) @ np.r_[rq.centre, 1.0]
    glat, glon = px_to_latlon(p[0] / p[2], p[1] / p[2], tile, tshape[1], tshape[0])
    n, e = -rq.axis_ne * ray_scale  # ray_scale = matched height over the assumed one (config height_match), 1 otherwise
    if ray_rot_deg:  # audit 19 Nov (rot_turn_min_deg): the offset turned by the homography's rotation (a compass error shows as a large image rotation)
        c_, s_ = np.cos(np.radians(ray_rot_deg)), np.sin(np.radians(ray_rot_deg)); n, e = n * c_ - e * s_, n * s_ + e * c_
    lat, lon = offset_latlon(glat, glon, e, n)
    return dict(lat=float(lat), lon=float(lon), ground_lat=float(glat), ground_lon=float(glon), offset_n=float(n), offset_e=float(e))


def position_pnp(inlier_pts, rq, tile, tshape, crop_gsd, max_attitude_error_deg=15.0):
    """Camera position by planar PnP (IPPE, nadir.position.planar_position) from the RANSAC inliers: object points = crop pixels as metres on the ground plane (north, east, 0) around the
    crop centre, image points = window pixels traced back to the ORIGINAL frame. A planar fit has a two-pose ambiguity: select by reprojection, but only use it when its camera attitude is
    consistent with the recorded gimbal attitude. Otherwise return None and let the caller retain the ray position. None if < 6 inliers, no pose, or the selected pose exceeds the
    declared attitude gate; else dict(lat, lon, height_m, reprojection_px, attitude_error_deg, n_candidates)."""
    pts = np.asarray(inlier_pts, float)
    if len(pts) < 6:
        return None
    th, tw = tshape
    obj = np.c_[(th / 2 - pts[:, 3]) * crop_gsd, (pts[:, 2] - tw / 2) * crop_gsd, np.zeros(len(pts))]  # as nadir.uav_position.planar_pnp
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
