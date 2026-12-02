"""Regression checks for per-frame context and the Python 3.10 runtime."""
import ast
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from rasterio.coords import BoundingBox
from rasterio.transform import from_origin
from nadir.dem_height import GroundHeight

from nadirx.pipeline import Pipeline
from nadirx.fine_speed import QueryCacheMinima


class AuditTests(unittest.TestCase):
    def test_python310_grammar(self):
        root = Path(__file__).resolve().parents[1]
        for path in (root / "nadirx").rglob("*.py"):
            ast.parse(path.read_text(), filename=str(path), feature_version=(3, 10))

    def test_datum_with_two_priors_in_one_cell(self):
        engine = object.__new__(Pipeline)
        dem = Mock()
        dem.ground.side_effect = lambda lat, lon: 1e5 * lat
        engine._dem_obj = lambda: dem
        first = engine._dem_range(27, 71)
        second = engine._dem_range(27.001, 71)
        self.assertAlmostEqual(second[0] - first[0], 100)
        self.assertEqual(engine._dem_range(27, 71), first)

    def test_batch_elevation_edges_zero_and_nodata(self):
        dem = object.__new__(GroundHeight)
        tile = np.arange(25, dtype=float).reshape(5, 5)
        tile[3, 3] = np.nan
        dem.tiles = [(BoundingBox(0, 0, 5, 5), from_origin(0, 5, 1, 1), tile)]
        lon, lat = np.meshgrid(np.linspace(-.5, 5.5, 13), np.linspace(-.5, 5.5, 13))
        scalar = np.array([dem.ground(y, x) for x, y in zip(lon.flat, lat.flat)], float)
        np.testing.assert_allclose(dem.ground_many(lat, lon).ravel(), scalar, equal_nan=True)
        self.assertEqual(dem.ground_many([4.5], [.5])[0], 0.0)

    def test_query_cache_releases_frame(self):
        cache = object.__new__(QueryCacheMinima)
        cache._qobj = cache._qfeat = cache._qkey = object()
        cache.reset_query()
        self.assertEqual((cache._qobj, cache._qfeat, cache._qkey), (None, None, None))


if __name__ == "__main__":
    unittest.main()
