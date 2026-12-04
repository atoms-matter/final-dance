import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin

from coarse.map_reader import Pan, _pan_overview_percentiles
from nadir.d1 import stretch_limits


class PanPercentiles(unittest.TestCase):
    def test_coarse_stretch_matches_native_overview(self):
        rng = np.random.default_rng(23)
        pixels = rng.integers(1, 2048, (1197, 2137), dtype=np.uint16)
        pixels[:, :100] = 0
        with TemporaryDirectory() as out:
            path = Path(out) / "pan.tif"
            with rasterio.open(
                path, "w", driver="GTiff", height=pixels.shape[0], width=pixels.shape[1],
                count=1, dtype="uint16", nodata=0, transform=from_origin(401000, 3010000, .28, .28),
            ) as dst:
                dst.write(pixels, 1)
            pan = Pan(path)
            src = pan.src()
            try:
                overview = src.read(
                    [1], out_shape=(1, src.height // 32, src.width // 32),
                    resampling=Resampling.average,
                ).astype(np.float32)
                expected = np.percentile(overview.mean(0)[overview.min(0) > 0], [1, 99])
                np.testing.assert_array_equal((pan.lo, pan.hi), expected)
            finally:
                src.close()

    def test_coarse_percentiles_preserve_linear_interpolation(self):
        for pixels in ([0, 1], [0, 1, 65535], [0, 1, 2, 2, 65535, 0]):
            overview = np.array(pixels, dtype=np.uint16)
            expected = np.percentile(overview[overview > 0].astype(np.float32), [1, 99])
            np.testing.assert_array_equal(_pan_overview_percentiles(overview), expected)

    def test_reference_percentiles(self):
        rng = np.random.default_rng(44)
        with TemporaryDirectory() as out:
            for shape, overview in [((3, 7), 16), ((97, 179), 16), ((3157, 3119), 3)]:
                path = Path(out) / "pan.tif"
                a = rng.integers(0, 2048, shape, dtype=np.uint16)
                a[:shape[0]//3, :shape[1]//2] = 0
                with rasterio.open(path, "w", driver="GTiff", height=shape[0], width=shape[1],
                                   count=1, dtype="uint16", nodata=0, transform=from_origin(401000,3010000,.28,.28)) as dst:
                    dst.write(a, 1)
                with rasterio.open(path) as src:
                    b = src.read([1,1,1], out_shape=(3,max(1,shape[0]//overview),max(1,shape[1]//overview)),
                                 resampling=Resampling.average).astype(np.float32)
                    expected = np.percentile(b[:, b.min(0)>0], [1,99.5])
                np.testing.assert_allclose(stretch_limits(path, overview), expected, rtol=0, atol=1e-8)

if __name__ == "__main__":
    unittest.main()
