"""Identical CFOG/structural ranking with a shared fine-scale crop."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from coarse.photo import load_frame
from coarse.rankers import cfog


class CfogSharedInputsTests(unittest.TestCase):
    def test_rankings_and_crop_reads(self):
        ranker = cfog.Cfog("cpu", antialias=True)
        cam = {
            "cam_fx": 200.0, "cam_fy": 198.0, "cam_cx": 160.0, "cam_cy": 128.0,
            "cam_k1": 0.0, "cam_k2": 0.0, "cam_k3": 0.0, "cam_p1": 0.0, "cam_p2": 0.0,
            "yaw": 31.0, "roll": 2.0, "pitch": -4.0,
        }
        fine, coarse = cfog.band_of(0.5)
        features = (("cfog_fine", fine, cfog.cfog), ("cfog_coarse", coarse, cfog.cfog),
                    ("struct", fine, cfog.structural))
        scene = SimpleNamespace(north_az=lambda lat, lon: -0.8)
        rng = np.random.default_rng(731)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "query.png")
            self.assertTrue(cv2.imwrite(path, rng.integers(1, 65535, (256, 320), dtype=np.uint16)))
            frame = dict(path=path, cam=cam, key="sample", lat=0.0, lon=0.0, gsd=0.5, h=100.0)
            img = load_frame(path, cam)

            def crop(folder, gsd, x, y, size):
                pixels = np.random.default_rng(int(x + 10 * y)).integers(1, 256, (size, size), dtype=np.uint8)
                return pixels, x, y

            with patch.object(cfog, "PRIOR_M", 80), patch.object(ranker, "crop", side_effect=crop) as read:
                for x in (350.0, 450.0):
                    expected = {
                        name: ranker.one(frame, img, -0.8, directory, gsd, x, 350.0, {}, feat)
                        for name, gsd, feat in features
                    }
                    read.reset_mock()
                    self.assertEqual(ranker.locate(frame, scene, directory, x, 350.0), expected)
                    self.assertEqual([call.args[1] for call in read.call_args_list], [fine, coarse])
