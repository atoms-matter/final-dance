import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np

import match_edm as me
import match_minima as mm


class CenterWindowTests(unittest.TestCase):
    def test_window_is_centred_on_the_crop(self):
        t = np.arange(1200 * 1200, dtype=np.uint32).reshape(1200, 1200).astype(np.uint8)
        q = np.full((256, 320), 77, np.uint8)
        qc, tc, sq, oq, st, ot = mm.center_view(q, t)
        self.assertEqual(tc.shape, (me.EDM_H, me.EDM_W))
        np.testing.assert_array_equal(ot, [280, 360])  # a 1200 px crop: grid windows start at x = 0 / 560, the centred one at 280 sees the centre without the seam
        np.testing.assert_array_equal(tc, t[360:360 + 480, 280:280 + 640])
        np.testing.assert_array_equal(oq, [-(640 - 320) // 2, -(480 - 256) // 2])
        self.assertEqual(int(qc[(480 - 256) // 2 + 10, (640 - 320) // 2 + 10]), 77)  # the query is pasted centred

    def test_coordinates_roundtrip(self):
        t = np.zeros((1200, 1200), np.uint8)
        q = np.zeros((256, 320), np.uint8)
        _, _, sq, oq, st, ot = mm.center_view(q, t)
        # the query centre (160, 128) sits at the canvas centre (320, 240) -> the crop centre (600, 600)
        c_canvas = np.array([320.0, 240.0])
        np.testing.assert_allclose(c_canvas * sq + oq, [160, 128])
        np.testing.assert_allclose(c_canvas * st + ot, [600, 600])

    def test_small_crop_has_window_at_zero(self):
        _, _, _, _, _, ot = mm.center_view(np.zeros((100, 100), np.uint8), np.zeros((300, 400), np.uint8))
        np.testing.assert_array_equal(ot, [0, 0])


if __name__ == "__main__":
    unittest.main()
