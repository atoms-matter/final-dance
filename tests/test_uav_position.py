import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from nadir import position as P
from nadir import thermal, uav_position as U
from nadir.geo import offset_latlon, px_to_latlon

ROW = dict(width=1280, height=1024, fov=35.4, yaw=88.0, rel_height=250.0)
TILE = dict(lat_min=28.20, lat_max=28.2054, lon_min=113.00, lon_max=113.0061)  # ~600 m
TSHAPE = (1200, 1200)  # 0.5 m/px crop


def rec(**att):
    r = thermal.camera_fields(ROW)
    r["attitude_deg"].update(att)
    return r


class UavPositionTests(unittest.TestCase):
    def setUp(self):
        self.H = np.array([[1, 0, 400.0], [0, 1, 300.0], [0, 0, 1]])  # query (320 x 256) -> crop, translation only
        self.q = (256, 320)

    def test_stabilised_nadir_equals_centre(self):
        a = U.uav_position(self.H, self.q, TILE, TSHAPE, rec(), "camera")
        b = U.uav_position(self.H, self.q, TILE, TSHAPE, rec(), "centre")
        self.assertEqual((a["lat"], a["lon"]), (b["lat"], b["lon"]))
        self.assertEqual((a["offset_n"], a["offset_e"]), (0.0, 0.0))

    def test_tilt_offset(self):
        for pitch, roll in ((10, 0), (0, -7), (12, 5)):
            r = rec(yaw=40.0, pitch=pitch, roll=roll)
            a = U.uav_position(self.H, self.q, TILE, TSHAPE, r, "camera")
            ray = P.ray_ned(((1280 - 1) / 2, (1024 - 1) / 2), U.camera_matrix(r["camera"]), None, 40.0, pitch, roll)
            want = -250.0 * ray[:2] / ray[2]
            np.testing.assert_allclose([a["offset_n"], a["offset_e"]], want, atol=1e-9)
            self.assertGreater(np.hypot(*want), 40 if pitch == 12 else 20)

    def test_camera_position_roundtrip(self):
        """Forward-project a ground point from a tilted camera: the recovered camera position is the true one."""
        r = rec(yaw=130.0, pitch=15.0, roll=-8.0)
        K = U.camera_matrix(r["camera"])
        C = np.array([30.0, -80.0, -250.0])  # NED camera position, 250 m up
        R = P.camera_to_ned(130.0, 15.0, -8.0).T
        rv, _ = cv2.Rodrigues(R)
        t = -R @ C
        ray = P.ray_ned(((1280 - 1) / 2, (1024 - 1) / 2), K, None, 130.0, 15.0, -8.0)
        ground = C + ray * (-C[2] / ray[2])  # where the centre ray meets z = 0
        got = P.camera_xy_from_ground(ground[:2], ((1280 - 1) / 2, (1024 - 1) / 2), K, None, 130.0, 15.0, -8.0, 250.0)
        np.testing.assert_allclose(got, C[:2], atol=1e-9)

    def test_preprocess_inverse_and_centre(self):
        pre = U.Preprocess((1280, 1024), 211.226, 88.0, 0.5, 35.4)
        pts = np.array([[10.5, 20.5], [600.0, 500.0], [1270.0, 1000.0]])
        np.testing.assert_allclose(pre.to_orig(pre.to_pre(pts)), pts, atol=1e-9)
        c = pre.to_pre([[(1280 - 1) / 2, (1024 - 1) / 2]])[0]
        np.testing.assert_allclose(c, [pre.shape[1] / 2, pre.shape[0] / 2], atol=1.0)  # the original centre is the preprocessed centre (< 1 px)
        want = cv2.warpAffine(np.zeros((16, 16), np.uint8), np.eye(2, 3), (4, 4))  # shape sanity of the cv2 call used
        self.assertEqual(want.shape, (4, 4))

    def test_planar_pnp_recovers_position(self):
        r = rec(yaw=0.0, pitch=0.0, roll=0.0)
        K = U.camera_matrix(r["camera"])
        pre = U.Preprocess((1280, 1024), 250.0, 0.0, 0.5, 35.4)
        rng = np.random.default_rng(0)
        obj = np.c_[rng.uniform(-80, 80, (60, 2)), np.zeros(60)]  # N, E metres around the nadir point
        C = np.array([10.0, -6.0, -250.0])
        R = P.camera_to_ned(0.0, 0.0, 0.0).T
        rv, _ = cv2.Rodrigues(R)
        uv, _ = cv2.projectPoints(obj, rv, -R @ C, K, None)
        pre_px = pre.to_pre(uv.reshape(-1, 2))
        tile = dict(lat_min=28.0, lat_max=28.0054, lon_min=113.0, lon_max=113.0061)
        tpx = np.c_[obj[:, 1] / 0.5 + 600, 600 - obj[:, 0] / 0.5]  # crop pixels of those ground points (north up, 0.5 m/px, centre = crop centre)
        got = U.planar_pnp(np.c_[pre_px, tpx], tile, TSHAPE, 0.5, r, pre)
        clat, clon = (tile["lat_min"] + tile["lat_max"]) / 2, (tile["lon_min"] + tile["lon_max"]) / 2
        wlat, wlon = offset_latlon(clat, clon, C[1], C[0])
        from nadir.geo import haversine_m
        self.assertLess(haversine_m(got["lat"], got["lon"], wlat, wlon), 0.05)
        self.assertAlmostEqual(got["height_m"], 250.0, delta=0.05)
        self.assertLess(got["reprojection_px"], 1e-3)

    def test_missing_fields_fail_loudly(self):
        with self.assertRaises(KeyError):
            U.uav_position(self.H, self.q, TILE, TSHAPE, {"camera": {}}, "camera")
        with self.assertRaises(ValueError):
            U.uav_position(self.H, self.q, TILE, TSHAPE, rec(), "bogus")


if __name__ == "__main__":
    unittest.main()
