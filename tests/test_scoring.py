import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from nadir import scoring
from nadir.geo import geodesic_m, haversine_m


class ScoringTests(unittest.TestCase):
    def test_boundaries(self):
        np.testing.assert_array_equal(scoring.official_points([8, 16, 32, 64, 64.00001], 8), [10, 6, 3, 0, -20])
        scoring.LEGACY = False
        np.testing.assert_array_equal(scoring.points([8, 16, 32, 64, 64.00001], 8), [10, 6, 3, 0, -20])

    def test_native_intrinsics_and_altitude(self):
        self.assertEqual(scoring.sigma_m(50, 1000), scoring.sigma_m(100, 1000))  # the altitude is floored at 100 m
        self.assertGreater(scoring.sigma_m(1000, 155), scoring.sigma_m(1000, 310))
        self.assertAlmostEqual(float(scoring.sigma_m(250.0, 2005.385)), float(np.sqrt(64 + (3 * 250 / 2005.385) ** 2)))

    def test_missing_focal_length_fails_loudly(self):
        for f in (0, np.nan, -1, None):
            with self.assertRaises((ValueError, TypeError)):
                scoring.sigma_m(1000, f)
        with self.assertRaises(ValueError):
            scoring.query_sigma({"height_takeoff_m": 250.0})  # no camera record
        with self.assertRaises(ValueError):
            scoring.query_sigma({"camera": {"f_px": 2000.0}})  # no height
        scoring.LEGACY = False
        with self.assertRaises(ValueError):
            scoring.points([10.0], None)  # no silent fallback to the legacy bands
        with self.assertRaises(ValueError):
            scoring.points([10.0], [np.nan])
        with self.assertRaises(ValueError):
            scoring.summarize([10.0], [50.0], 30)  # sigma missing

    def test_legacy_is_explicit(self):
        scoring.LEGACY = True
        try:
            np.testing.assert_array_equal(scoring.points([50, 200, 400, 600]), [8, 4, 2, -4])
        finally:
            scoring.LEGACY = False

    def test_summarize_official(self):
        out = scoring.summarize([5.0, 30.0, np.nan, 200.0], [50, 50, 50, 50], 35, sigma=[8.0] * 4)
        self.assertEqual(out["ps_score"], 10 + 3 - 20)
        self.assertAlmostEqual(out["accuracy"], (10 + 3 - 20) / 40)

    def test_wgs84_geodesic(self):
        self.assertAlmostEqual(geodesic_m(0, 0, 0, 1), 111319.490793, places=5)
        self.assertAlmostEqual(geodesic_m(28.2, 113.0, 28.2, 113.0), 0.0)
        self.assertTrue(np.isnan(geodesic_m(28.2, 113.0, np.nan, 113.0)))
        np.testing.assert_allclose(geodesic_m([0, 28.2], [0, 113.0], [0, 28.2], [1, 113.001]), [111319.490793, geodesic_m(28.2, 113.0, 28.2, 113.001)])
        d = geodesic_m(28.2, 113.0, 28.2, 113.001)
        self.assertLess(abs(d - haversine_m(28.2, 113.0, 28.2, 113.001)) / d, 0.005)  # the sphere is within half a percent here


if __name__ == "__main__":
    unittest.main()
