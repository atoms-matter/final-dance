"""audit 19 Nov: DEM height-above-ground unit checks (python -m unittest tests/test_dem_height.py, with rasterio and the GLO-30 tiles in $NADIR_TEST_DEM)."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "fine_bs"))
from nadir.dem_height import GroundHeight

DEM = os.environ.get("NADIR_TEST_DEM", os.path.expanduser("~/Desktop/Ideaforge/final-audit-2026-11-19/local/dem"))


class T(unittest.TestCase):
    def setUp(self):
        self.g = GroundHeight(DEM)

    def test_ground_dev2(self):     # dev2 desert: GLO-30 ground 182-214 m (rasterio sample)
        z = self.g.ground(27.061491, 71.484016)
        self.assertTrue(180 < z < 215, z)

    def test_agl_identity(self):    # agl = alt + takeoff - ground
        z = self.g.ground(27.061491, 71.484016)
        self.assertAlmostEqual(self.g.height_above_ground(27.061491, 71.484016, 100.9, 191.0), 100.9 + 191.0 - z, places=4)

    def test_outside_and_floor(self):
        self.assertIsNone(self.g.ground(10.0, 10.0))
        self.assertEqual(self.g.height_above_ground(10.0, 10.0, 300.0, 191.0), 300.0)              # outside the DEM: alt kept
        self.assertEqual(self.g.height_above_ground(27.061491, 71.484016, 100.0, 0.0), 25.0)        # a missing take-off (0) would collapse to the floor: the pipeline must not call it then


if __name__ == "__main__":
    unittest.main()
