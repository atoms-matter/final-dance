import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from nadir.d1 import stretch_limits


class PanPercentiles(unittest.TestCase):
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
