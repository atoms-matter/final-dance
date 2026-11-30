import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from nadir import oblique as OB
from nadir.geo import geodesic_m, meters_per_deg, offset_latlon

CONV = OB.Convention()


def texture(n, e):
    return (127 + 60 * np.sin(n / 7.3 + 0.4 * np.sin(e / 11.0)) + 50 * np.cos(e / 5.1 + n / 23.0)).astype(np.float32)


def synthetic(rec, conv):
    """The native frame of a flat textured ground seen by the oblique camera: every pixel's ray hits the plane at height_agl_m."""
    cam, K, R, h = rec["camera"], OB.camera_matrix(rec["camera"]), OB.camera_to_ned(rec, conv), rec["height_agl_m"]
    u, v = np.meshgrid(np.arange(cam["width"], dtype=np.float64), np.arange(cam["height"], dtype=np.float64))
    rays = (np.stack([(u - cam["cx"]) / cam["f_px"], (v - cam["cy"]) / cam["f_px"], np.ones_like(u)], -1)) @ R.T
    ground = h * rays[..., :2] / rays[..., 2:3]
    return texture(ground[..., 0], ground[..., 1]).clip(0, 255).astype(np.uint8)


def rec(yaw, pitch, h=200.0):
    return dict(camera=OB.camera(), attitude_deg=dict(yaw=yaw, pitch=pitch, roll=0.0), height_agl_m=h, height_takeoff_m=h)


class ObliqueTests(unittest.TestCase):
    def test_optical_axis_ground_point(self):
        r = rec(90.0, -30.0)  # looking east, 30 deg below the horizon: height / tan(30) ahead
        n, e = OB.optical_ne(r, CONV)
        self.assertAlmostEqual(n, 0.0, places=6)
        self.assertAlmostEqual(e, 200.0 / np.tan(np.radians(30)), places=4)
        n, e = OB.optical_ne(rec(0.0, -45.0), CONV)  # north, 45 deg: as far as high
        self.assertAlmostEqual(n, 200.0, places=4)
        self.assertAlmostEqual(e, 0.0, places=6)

    def test_rectified_window_is_the_ground(self):
        for yaw, pitch in ((0.0, -30.0), (137.0, -35.0), (250.0, -40.0)):
            r = rec(yaw, pitch)
            native = synthetic(r, CONV)
            rq = OB.Rectified(native, r, CONV, 1.0, (200, 260))
            m = rq.meta
            n = m["north_at_top_edge_m"] - (np.arange(200) + 0.5)
            e = m["east_at_left_edge_m"] + (np.arange(260) + 0.5)
            ideal = texture(n[:, None], e[None, :])
            ok = rq.valid & cv2.erode(rq.valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            self.assertGreater(ok.mean(), 0.5)
            self.assertLess(np.abs(rq.image.astype(float) - ideal)[ok].mean(), 4.0, (yaw, pitch))  # texture is smooth: interpolation error only
            self.assertTrue(np.allclose(rq.to_original(rq.centre[None]), [[OB.camera()["cx"], OB.camera()["cy"]]], atol=1e-3))

    def _homography(self, rq, tile_centre_ne, tshape, g):
        """rectified window px -> crop px for a crop centred tile_centre_ne metres (north, east) from the camera foot."""
        th, tw = tshape
        s = rq.gsd
        A = np.array([[s / g, 0, tw / 2 + (rq.meta["east_at_left_edge_m"] + s / 2 - tile_centre_ne[1]) / g],
                      [0, s / g, th / 2 - (rq.meta["north_at_top_edge_m"] - s / 2 - tile_centre_ne[0]) / g], [0, 0, 1.0]])
        return A

    def test_ray_position_and_pnp_recover_the_camera(self):
        r = rec(300.0, -33.0, h=230.0)
        native = synthetic(r, CONV)
        rq = OB.Rectified(native, r, CONV, 0.5, (480, 640))
        clat, clon, g, tshape = 28.26, 113.0, 0.5, (1200, 1200)
        shift = (-60.0, 45.0)  # the crop centre, metres north / east of the camera foot... the truth is the camera foot
        lo, hi = offset_latlon(clat, clon, -tshape[1] * g / 2, -tshape[0] * g / 2), offset_latlon(clat, clon, tshape[1] * g / 2, tshape[0] * g / 2)
        tile = dict(lat_min=lo[0], lat_max=hi[0], lon_min=lo[1], lon_max=hi[1])
        H = self._homography(rq, shift, tshape, g)
        # the camera foot is the crop centre minus `shift`
        truth = offset_latlon(clat, clon, -shift[1], -shift[0])
        pos = OB.position_ray(H, rq, tile, tshape)
        self.assertLess(geodesic_m(pos["lat"], pos["lon"], truth[0], truth[1]), 0.5)
        # inliers: window pixels and their crop pixels under the same H
        rng = np.random.default_rng(0)
        q = rng.uniform([20, 20], [620, 460], (80, 2))
        t = (H @ np.c_[q, np.ones(len(q))].T).T
        t = t[:, :2] / t[:, 2:3]
        pnp = OB.position_pnp(np.c_[q, t], rq, tile, tshape, g)
        self.assertIsNotNone(pnp)
        self.assertLess(geodesic_m(pnp["lat"], pnp["lon"], truth[0], truth[1]), 3.0)
        self.assertAlmostEqual(pnp["height_m"], 230.0, delta=4.0)
        self.assertLess(pnp["reprojection_px"], 1.0)

    def test_pnp_rejects_attitude_inconsistent_pose(self):
        r = rec(300.0, -33.0, h=230.0)
        native = synthetic(r, CONV)
        rq = OB.Rectified(native, r, CONV, 0.5, (480, 640))
        pts = np.zeros((6, 4), dtype=float)
        tile = dict(lat_min=28.25, lat_max=28.27, lon_min=112.99, lon_max=113.01)
        bad = dict(camera_position=np.array([0.0, 0.0, -230.0]), reprojection_px=1.0,
                   attitude_error_rad=np.radians(16.0))
        with patch.object(OB.P, "planar_position", return_value=[bad]):
            self.assertIsNone(OB.position_pnp(pts, rq, tile, (1200, 1200), 0.5))

class TestPSConvention(unittest.TestCase):
    """Convention(kind="ps"): the revised-PS body attitude (pitch = roll = 0 nadir, image up = yaw + 180), as the d1 dev data."""

    def rec(self, yaw, pitch, roll, h=100.0):
        return dict(camera=dict(width=320, height=256, f_px=200.0, cx=159.5, cy=127.5, dist=None), attitude_deg=dict(yaw=yaw, pitch=pitch, roll=roll), height_agl_m=h)

    def test_nadir_axis_is_vertical_and_image_up_is_yaw_plus_180(self):
        conv = OB.Convention(kind="ps")
        r = self.rec(30.0, 0.0, 0.0)
        np.testing.assert_allclose(OB.optical_ne(r, conv), 0.0, atol=1e-9)
        up = OB.camera_to_ned(r, conv) @ np.array([0.0, -1.0, 0.0])  # the camera's image-up direction (-y) on the ground
        self.assertAlmostEqual(np.degrees(np.arctan2(up[1], up[0])) % 360, (30.0 + 180.0) % 360, places=6)

    def test_pitch_moves_the_axis_along_the_heading(self):
        conv = OB.Convention(kind="ps")
        n, e = OB.optical_ne(self.rec(90.0, 10.0, 0.0), conv)  # heading east, tilted 10 deg
        self.assertAlmostEqual(e, 100.0 * np.tan(np.radians(10.0)), places=6)
        self.assertAlmostEqual(n, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()