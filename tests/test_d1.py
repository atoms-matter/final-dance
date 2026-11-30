import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from nadir import d1


def _row(name, **kw):
    r = dict(filename=name, lat_sc=19.1, lon_sc=73.1, lat_gtruth=19.1, lon_gtruth=73.1, alt=150.0, alt_takeoff_pt_dem=4, yaw=84.0, pitch=352.0, roll=1.7, cam_fx=200.27, cam_fy=200.20, cam_cx=158.9,
             cam_cy=131.7, cam_k1=-0.257, cam_k2=0.048, cam_k3=0.0, cam_p1=0.0001, cam_p2=0.0015)
    r.update(kw)
    return r


class TestQueries(unittest.TestCase):
    def test_manifest_is_truth_free_and_undistorted(self):
        with tempfile.TemporaryDirectory() as t:
            src, out = Path(t) / "d1", Path(t) / "out"
            src.mkdir()
            rng = np.random.default_rng(0)
            for n in ("a.png", "b.png"):
                cv2.imwrite(str(src / n), rng.integers(20000, 23000, (256, 320)).astype(np.uint16))
            pd.DataFrame([_row("a.png"), _row("b.png", alt=300.0)]).to_csv(src / "metadata.csv", index=False)
            rows = d1.build_queries(src, out, prior={"a": (19.2, 73.2), "b": (19.3, 73.3)})
            raw = (out / "queries.json").read_text()
            for k in ("lat_gtruth", "lat_sc", "gt_lat"):
                self.assertNotIn(k, raw)
            r = rows[1]
            self.assertIsNone(r["camera"]["dist"])
            self.assertAlmostEqual(r["camera"]["f_px"], 200.235)
            self.assertEqual((r["height_takeoff_m"], r["height_agl_m"]), (300.0, 300.0))
            self.assertEqual(r["attitude_deg"]["pitch"], 352.0)  # raw CSV attitude
            self.assertEqual(r["prior_lat"], 19.3)
            self.assertEqual(json.loads((out / "gt.json").read_text())["a"], dict(gt_lat=19.1, gt_lon=73.1))
            self.assertAlmostEqual(json.loads((out / "meta.json").read_text())["a"]["pitch"], -8.0)
            im = cv2.imread(str(out / "images" / "a.png"), cv2.IMREAD_UNCHANGED)
            self.assertEqual((im.dtype, im.shape), (np.uint16, (256, 320)))

    def test_undistort_straightens_a_line(self):
        K, dist = d1.camera_of(_row("x"))
        Kn = K.copy()
        Kn[0, 0] = Kn[1, 1] = (K[0, 0] + K[1, 1]) / 2
        xs = np.arange(10, 310)
        line = np.c_[(xs - Kn[0, 2]) / Kn[0, 0], np.full(len(xs), (40 - Kn[1, 2]) / Kn[1, 1]), np.ones(len(xs))]
        px = cv2.projectPoints(line, np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
        img = np.zeros((256, 320), np.uint16)
        for x, y in px.round().astype(int):
            if 0 <= x < 320 and 0 <= y < 256:
                img[y, x] = 60000
        out, _ = d1.undistort(img, K, dist)
        ys, xs2 = np.nonzero(out > 30000)
        self.assertGreater(len(xs2), 100)
        self.assertLess(np.ptp(ys), 4)  # the distorted curve spans many more rows
        self.assertGreater(np.ptp(px[:, 1]), 8)

    def test_prior_is_bounded_clipped_and_seeded(self):
        fw = lambda lo, la: (lo * 1e5, la * 1e5)
        bw = lambda x, y: (x / 1e5, y / 1e5)
        b = (0.0, 0.0, 1e5, 1e5)
        a = [d1.simulate_prior(0.01, 0.01, np.random.default_rng(3), 5000, fw, bw, b) for _ in range(2)]
        self.assertEqual(a[0], a[1])
        rng = np.random.default_rng(1)
        for _ in range(50):
            la, lo = d1.simulate_prior(0.5, 0.5, rng, 5000, fw, bw, b)
            self.assertLessEqual(np.hypot((la - 0.5) * 1e5, (lo - 0.5) * 1e5), 5000 + 1e-6)
        la, lo = d1.simulate_prior(0.0, 0.0, np.random.default_rng(5), 5000, fw, bw, b)
        self.assertTrue(0 <= la <= 1 and 0 <= lo <= 1)


class TestReference(unittest.TestCase):
    def test_windowed_rgb_copy(self):
        import rasterio
        from rasterio.transform import from_origin
        with tempfile.TemporaryDirectory() as t:
            src, dst = Path(t) / "s.tif", Path(t) / "d.tif"
            a = np.full((6, 300, 400), 1000, np.uint16)
            a[0, :, :200] = 3000
            a[:, :, 380:] = 0  # nodata strip
            with rasterio.open(src, "w", driver="GTiff", count=6, dtype="uint16", width=400, height=300, crs="EPSG:32643", transform=from_origin(296000, 2118000, 0.3, 0.3), nodata=0) as s:
                s.write(a)
            info = d1.build_rgb_reference(src, dst, gsd=0.6, block_rows=32, limits=(500, 4000))
            with rasterio.open(dst) as d:
                self.assertEqual((d.count, d.dtypes[0], d.width, d.height, d.res), (3, "uint8", 200, 150, (0.6, 0.6)))
                self.assertEqual((d.bounds.left, d.bounds.top), (296000, 2118000))
                x = d.read()
            self.assertGreater(x[0, 10, 10], x[0, 10, 150])  # red 3000 vs 1000 left / right
            self.assertTrue((x[:, :, 195:] == 0).all())
            self.assertGreaterEqual(x[:, :, :189].min(), 1)  # valid pixels never 0
            self.assertEqual(info["width"], 200)
            lo, hi = d1.stretch_limits(src, overview=4)  # valid pixels only: the nodata strip does not pull lo to 0
            self.assertTrue(900 <= lo < hi <= 3000)


if __name__ == "__main__":
    unittest.main()
