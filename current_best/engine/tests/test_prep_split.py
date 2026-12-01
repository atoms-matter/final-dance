"""A token level built in shards (Store.write with bands, then Store.finish) writes the same files as one whole build.
CPU, fake map and fake extractor (no weights): python -m unittest tests.test_prep_split"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from coarse.rankers import dino_tokens as PL  # noqa: E402


class Scene:
    """3.1 x 2.3 km of smooth fake terrain with a blank corner (zero = no data)."""
    b = SimpleNamespace(left=500000.0, right=503100.0, bottom=4000000.0, top=4002300.0)

    def window(self, x, y, px, mpp):
        xs, ys = x + (np.arange(px) + 0.5) * mpp, y - (np.arange(px) + 0.5) * mpp
        X, Y = np.meshgrid(xs, ys)
        a = 128 + 60 * np.sin(X / 37.0) * np.cos(Y / 53.0) + 40 * np.sin((X + Y) / 211.0)
        valid = ~((X < 500400) & (Y > 4002000)) & (X <= self.b.right) & (Y >= self.b.bottom)
        return (np.clip(a, 1, 255) * valid).astype(np.uint8)[None], valid


class Ext:
    """Stands in for Dino: per cell, 8 channels from the window's pixels alone, so a read's tokens never depend on its batch."""
    win, cell, keep, dev = 322, 14, 12, "cpu"
    n = win // cell

    def __call__(self, a):
        x = a.float() / 255
        f = torch.cat([F.avg_pool2d(x ** p, self.cell) for p in (1, 2, 3, 4)] + [F.max_pool2d(x, self.cell), -F.max_pool2d(-x, self.cell),
                       F.avg_pool2d(x.roll(3, -1), self.cell), F.avg_pool2d(x.roll(5, -2), self.cell)], 1)
        return {"v8": f}


class SplitBuild(unittest.TestCase):
    def test_split_equals_whole(self):
        sc, ext, log, lev = Scene(), Ext(), lambda m: None, 0
        PL.Store.CHUNK = 24           # 2 read rows per band, so this small map has several bands
        pcas = {"v8": (torch.zeros(8), None, None)}
        nb = PL.Store.n_bands(sc, ext, lev)
        self.assertGreaterEqual(nb, 4)
        with tempfile.TemporaryDirectory() as t:
            one, two = Path(t) / "one", Path(t) / "two"
            PL.Store.write(one, sc, ext, lev, pcas, 0, log, "v8")
            for i in range(3):          # three shards, as preprocess.build hands them out
                PL.Store.write(two, sc, ext, lev, pcas, 0, log, "v8", bands=list(range(nb))[i::3])
            with self.assertRaises(AssertionError):     # finish refuses while a band is missing
                (two / "band_1.done").rename(two / "x")
                PL.Store.finish(two, sc, ext, lev, pcas, log, "v8")
            (two / "x").rename(two / "band_1.done")
            PL.Store.finish(two, sc, ext, lev, pcas, log, "v8")
            names = sorted(p.name for p in one.glob("*.npy"))
            self.assertEqual(names, sorted(p.name for p in two.glob("*.npy")))
            for nm in names:
                np.testing.assert_array_equal(np.load(one / nm), np.load(two / nm), nm)
            self.assertEqual(json.load(open(one / "meta.json")), json.load(open(two / "meta.json")))
            v = np.concatenate([np.load(p).ravel() for p in one.glob("v_*.npy")])
            self.assertTrue(v.min() == 0 and v.max() == 1)      # the blank corner is left out, the rest kept


if __name__ == "__main__":
    unittest.main()
