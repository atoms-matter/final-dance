"""Batched coarse coordinates preserve scalar results and candidate order."""
import math
import unittest

import torch
from rasterio.crs import CRS
from rasterio.warp import transform

from coarse.rankers.dino_tokens import peak_coordinates
from nadirx.coarse import MapPan


class CoarseCoordinateBatchTests(unittest.TestCase):
    def test_ranked_peak_coordinates(self):
        ys = torch.tensor([41.2, 39.8, 37.3])
        xs = torch.tensor([7.1, 10.2, 15.2, 23.4])
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        ix, iy = torch.tensor([3, 0, 3, 1]), torch.tensor([0, 2, 0, 1])
        expected = [(float(xx[y, x]), float(yy[y, x])) for x, y in zip(ix, iy)]
        self.assertEqual(peak_coordinates(xx, yy, ix, iy), expected)
        self.assertEqual(peak_coordinates(xx, yy, ix[:0], iy[:0]), [])

    def test_map_projections(self):
        for epsg, lat, lon in [(32643, 27.0, 71.5), (32734, -33.2, 20.2)]:
            with self.subTest(epsg=epsg):
                scene = object.__new__(MapPan)
                scene.crs = CRS.from_epsg(epsg)
                points = [(500000.0, 6600000.0), (499000.1, 6603000.9), (500000.0, 6600000.0)]
                expected = []
                for x, y in points:
                    lons, lats = transform(scene.crs, "EPSG:4326", [x], [y])
                    expected.append((lats[0], lons[0]))
                self.assertEqual(scene.to_ll_many(points), expected)
                self.assertEqual(scene.to_ll_many([]), [])

                x0, y0 = scene.to_map([lat], [lon])
                x1, y1 = scene.to_map([lat + 100 / 111_320], [lon])
                north = math.degrees(math.atan2(x1[0] - x0[0], y1[0] - y0[0]))
                self.assertEqual(scene.north_az(lat, lon), north)
