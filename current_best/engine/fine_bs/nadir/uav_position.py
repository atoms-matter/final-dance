"""The UAV position of an accepted homography (the revised PS scores the UAV's GPS position, not the ground point under the image centre).

A homography H maps the (north-up, rescaled) query to a map crop; the ground point under the image centre is H applied to the query centre. The camera is body-mounted
and tilts with the UAV, so the position is that ground point minus the ray offset: the ORIGINAL image-centre pixel is undistorted with the native intrinsics, its ray is
rotated into NED with yaw / pitch / roll (nadir.position) and the plane height above ground, and the offset height_agl * ray_xy / ray_z is subtracted.
mode "centre" keeps the old output (the ground point itself). With a stabilised nadir camera (Thermal-UAV: pitch = roll = 0, principal point = image centre) the ray is
vertical and both modes agree exactly.

Query record fields (nadir.thermal.camera_fields builds them from the Thermal-UAV metadata; a missing one raises KeyError): camera {width, height, f_px, cx, cy, dist}
(native pixels), attitude_deg {yaw, pitch, roll}, height_takeoff_m (scoring), height_agl_m (geometry; flat ground at take-off height for now), altitude_m / heading_deg /
gsd_m (the preprocessing of the query image, scripts/build_queries_visloc.preprocess).
planar_pnp() is an optional second estimate from the RANSAC inliers (logged, not used for the answer yet).
"""
import numpy as np

from nadir import position as P
from nadir.geo import offset_latlon, px_to_latlon


def camera_matrix(cam):
    return np.array([[cam["f_px"], 0, cam["cx"]], [0, cam["f_px"], cam["cy"]], [0, 0, 1.0]])


def ground_point(H, qshape, tile, tshape):
    """(lat, lon) of the query centre through H (the old output)."""
    qh, qw = qshape
    p = np.asarray(H, float) @ np.array([qw / 2, qh / 2, 1.0])
    return px_to_latlon(p[0] / p[2], p[1] / p[2], tile, tshape[1], tshape[0])


def uav_position(H, qshape, tile, tshape, rec, mode="camera", ray_scale=1.0):
    """dict(lat, lon, ground_lat, ground_lon, offset_n, offset_e): mode "camera" = the ground point minus the ray offset, "centre" = the ground point."""
    glat, glon = ground_point(H, qshape, tile, tshape)
    if mode == "camera_foot":
        mode = "camera"
    if mode == "centre":
        return dict(lat=float(glat), lon=float(glon), ground_lat=float(glat), ground_lon=float(glon), offset_n=0.0, offset_e=0.0)
    if mode != "camera":
        raise ValueError(f"mode {mode!r}")
    cam, att = rec["camera"], rec["attitude_deg"]
    centre_px = ((cam["width"] - 1) / 2, (cam["height"] - 1) / 2)  # the original image centre, OpenCV integer-centre pixels
    n, e = P.camera_xy_from_ground([0.0, 0.0], centre_px, camera_matrix(cam), cam.get("dist"), att["yaw"], att["pitch"], att["roll"], rec["height_agl_m"])
    n, e = n * ray_scale, e * ray_scale  # ray_scale = matched height over the assumed one (config height_match), 1 otherwise
    lat, lon = offset_latlon(glat, glon, e, n)
    return dict(lat=float(lat), lon=float(lon), ground_lat=float(glat), ground_lon=float(glon), offset_n=float(n), offset_e=float(e))


class Preprocess:
    """The query preprocessing (scripts/build_queries_visloc.preprocess: resize to the target gsd, rotate north-up by -heading) as a pixel map, so a point of the
    preprocessed query can be traced back to the original image: OpenCV integer-centre pixels, original -> preprocessed is the resize (pixel centres kept)
    followed by the rotation matrix of cv2.warpAffine; the inverse is exact."""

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


def planar_pnp(inlier_pts, tile, tshape, crop_gsd, rec, pre):
    """Camera position from the inliers by planar PnP (IPPE, nadir.position.planar_position): object points = the crop pixels as metres on the ground plane (z = 0, NED:
    north, east), image points = the query pixels traced back to the original distorted image (pre = Preprocess). Returns None (< 4 inliers / no pose) or
    dict(lat, lon, height_m, reprojection_px, attitude_error_deg, n_candidates, alt_distance_m) of the best candidate by reprojection error (alt_distance_m = how far
    the other planar-ambiguity candidate is). Needs a spread of inliers; the caller declares the acceptance policy (none yet)."""
    pts = np.asarray(inlier_pts, float)
    if len(pts) < 4:
        return None
    cam, att = rec["camera"], rec["attitude_deg"]
    th, tw = tshape
    n_m = (th / 2 - pts[:, 3]) * crop_gsd
    e_m = (pts[:, 2] - tw / 2) * crop_gsd
    obj = np.c_[n_m, e_m, np.zeros(len(pts))]
    img = pre.to_orig(pts[:, :2])
    res = P.planar_position(obj, img, camera_matrix(cam), cam.get("dist"), P.camera_to_ned(att["yaw"], att["pitch"], att["roll"]))
    if not res:
        return None
    clat, clon = (tile["lat_min"] + tile["lat_max"]) / 2, (tile["lon_min"] + tile["lon_max"]) / 2
    c = res[0]["camera_position"]
    lat, lon = offset_latlon(clat, clon, c[1], c[0])
    alt = float(np.hypot(*(res[1]["camera_position"][:2] - c[:2]))) if len(res) > 1 else float("nan")
    return dict(lat=float(lat), lon=float(lon), height_m=float(-c[2]), reprojection_px=res[0]["reprojection_px"],
                attitude_error_deg=float(np.degrees(res[0]["attitude_error_rad"])), n_candidates=len(res), alt_distance_m=alt)
