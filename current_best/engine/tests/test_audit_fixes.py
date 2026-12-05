"""The 5 Dec audit's code fixes (AUDIT/review/02_funny.md), one test class per fix. CPU, fake map and fake extractor where weights would be needed.
python -m unittest tests.test_audit_fixes"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "fine_bs"), str(ROOT / "fine_bs" / "scripts")]
from coarse.rankers import dino_tokens as PL  # noqa: E402
from tests.test_prep_split import Ext, Scene  # noqa: E402


class BlankTop(Scene):
    """The fake map with its whole top 300 m blank (as d1's top edge): the first 32 reads see nothing but fill."""

    def window(self, x, y, px, mpp):
        a, valid = super().window(x, y, px, mpp)
        Y = y - (np.arange(px) + 0.5) * mpp
        keep = (Y < self.b.top - 300)[:, None]
        return (a * keep).astype(np.uint8), valid & keep


def _real_mean(sc, ext, mpp):
    """Mean token of real-ground cells over a dense grid of reads: what a good PCA centre should be near."""
    xy = PL.pca_reads(sc, ext, mpp, 10 ** 6)
    toks = []
    for x, y in xy:
        a, v = sc.window(x, y, ext.win, mpp)
        t = ext(torch.from_numpy(a)[None])["v8"][0].permute(1, 2, 0).flatten(0, 1)
        val = torch.nn.functional.avg_pool2d(torch.from_numpy(v.astype(np.float32))[None, None], ext.cell)[0, 0].flatten()
        toks.append(t[val >= PL.CELL_VALID])
    return torch.cat(toks).mean(0)


class PcaFit(unittest.TestCase):
    """Fix 1 (P4.5): pca_fit map_wide fits on real ground across the map; first_batch (old) fits on the first 32 reads, blank here."""

    def setUp(self):
        self.dims = PL.DEFAULTS["dims"]
        PL.DEFAULTS["dims"] = 4        # 8 fake channels -> 4, so the PCA has components (and pca_lowrank's randomness)
        PL.Store.CHUNK = 24

    def tearDown(self):
        PL.DEFAULTS["dims"] = self.dims
        PL.Store.CHUNK = 144

    def test_map_wide_ignores_blank(self):
        sc, ext, mpp = BlankTop(), Ext(), PL.mpp_of(0)
        pca, info = PL.fit_map_pca(sc, ext, mpp, 4, "v8", log=lambda m: None)
        self.assertEqual(info["mode"], "map_wide")
        self.assertGreater(info["real_ground_share"], 0.3)
        self.assertEqual(PL.first_batch_share(sc, ext, mpp), 0.0)      # the old fit's reads: all fill
        first = {}
        next(PL.read_rows(sc, ext, mpp, 4, first, 0, "v8"))            # the old path fits on its first batch
        real = _real_mean(sc, ext, mpp)
        self.assertLess((pca[0] - real).norm(), 0.2 * (first["v8"][0] - real).norm())

    def test_map_wide_deterministic(self):
        sc, ext, mpp = BlankTop(), Ext(), PL.mpp_of(0)
        a, _ = PL.fit_map_pca(sc, ext, mpp, 4, "v8", log=lambda m: None)
        torch.rand(5)       # the global RNG state must not matter
        b, _ = PL.fit_map_pca(sc, ext, mpp, 4, "v8", log=lambda m: None)
        for x, y in zip(a, b):
            if x is not None:
                self.assertTrue(torch.equal(x, y))


class Resume(unittest.TestCase):
    """Fix 2 (A.new1): a level interrupted after its first band, then resumed, equals a level built in one go (first_batch mode: the PCA is
    saved with the first band, so the resume reloads it instead of fitting a new one on the next band's reads)."""

    def setUp(self):
        self.dims = PL.DEFAULTS["dims"]
        PL.DEFAULTS["dims"] = 4
        PL.Store.CHUNK = 24

    def tearDown(self):
        PL.DEFAULTS["dims"] = self.dims
        PL.Store.CHUNK = 144

    def _resume(self, d, sc, ext, lev, log):
        """What preprocess.token_setup does for a first_batch stock store: reload the saved PCA if there is one."""
        made = sorted(Path(d).parent.glob("L*/pca.pt"), key=lambda q: int(q.parent.name[1:]))
        return {"v8": PL.Store.load_pca(made[0].parent, "cpu")} if made else {}

    def test_interrupted_equals_whole(self):
        sc, ext, log, lev = Scene(), Ext(), (lambda m: None), 0
        with tempfile.TemporaryDirectory() as t:
            one, two = Path(t) / "a" / "L0", Path(t) / "b" / "L0"
            torch.manual_seed(42)
            PL.Store.write(one, sc, ext, lev, {}, 0, log, "v8")
            real_rows, calls = PL.read_rows, [0]

            def dying(*a, **k):        # the build dies after the first band is on disk
                for x in real_rows(*a, **k):
                    yield x
                    calls[0] += 1
                    if calls[0] == 3:
                        raise KeyboardInterrupt
            PL.read_rows = dying
            torch.manual_seed(42)
            try:
                PL.Store.write(two, sc, ext, lev, {}, 0, log, "v8")
            except KeyboardInterrupt:
                pass
            finally:
                PL.read_rows = real_rows
            self.assertTrue((two / "band_0.done").exists() and not (two / "meta.json").exists())
            self.assertTrue((two / "pca.pt").exists())                   # saved with the first band
            torch.manual_seed(7)                                         # a different RNG state on the rerun
            PL.Store.write(two, sc, ext, lev, self._resume(two, sc, ext, lev, log), 0, log, "v8")
            names = sorted(p.name for p in one.glob("*.npy"))
            self.assertEqual(names, sorted(p.name for p in two.glob("*.npy")))
            for nm in names:
                np.testing.assert_array_equal(np.load(one / nm), np.load(two / nm), nm)
            self.assertEqual(json.load(open(one / "meta.json")), json.load(open(two / "meta.json")))


class SplitStock(unittest.TestCase):
    """Fix 9 (P7.1): with a map-wide PCA fitted first, a split build of the stock store equals the whole build."""

    def setUp(self):
        self.dims = PL.DEFAULTS["dims"]
        PL.DEFAULTS["dims"] = 4
        PL.Store.CHUNK = 24

    def tearDown(self):
        PL.DEFAULTS["dims"] = self.dims
        PL.Store.CHUNK = 144

    def test_split_equals_whole(self):
        sc, ext, log, lev = BlankTop(), Ext(), (lambda m: None), 0
        pca, _ = PL.fit_map_pca(sc, ext, PL.mpp_of(lev), 4, "v8", log=log)
        nb = PL.Store.n_bands(sc, ext, lev)
        with tempfile.TemporaryDirectory() as t:
            one, two = Path(t) / "one", Path(t) / "two"
            PL.Store.write(one, sc, ext, lev, {"v8": pca}, 0, log, "v8")
            for i in range(3):
                PL.Store.write(two, sc, ext, lev, {"v8": pca}, 0, log, "v8", bands=list(range(nb))[i::3])
            PL.Store.finish(two, sc, ext, lev, {"v8": pca}, log, "v8")
            for nm in sorted(p.name for p in one.glob("*.npy")):
                np.testing.assert_array_equal(np.load(one / nm), np.load(two / nm), nm)
            with self.assertRaises(AssertionError):      # first_batch: still refused, with the way out in the message
                PL.Store.write(Path(t) / "three", sc, ext, lev, {}, 0, log, "v8", bands=[0])


class PreprocessMarkers(unittest.TestCase):
    """Fix 3 (part): a 'skipped' bank marker is not done; a stock store refuses a second PCA mode."""

    def test_skipped_marker_not_done(self):
        from nadirx import preprocess as P
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "bank" / "512"
            p.parent.mkdir()
            Path(str(p) + ".done").write_text("skipped: no heads")
            self.assertFalse(P._done(p))
            P._mark(p)
            self.assertTrue(P._done(p))

    def test_pca_mode_guard(self):
        from nadirx import preprocess as P
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "tokens_stock" / "L0").mkdir(parents=True)
            (Path(t) / "tokens_stock" / "L0" / "band_0.done").write_text("")
            cfg = dict(tokens_variants=["stock"], pca_fit="map_wide")
            with self.assertRaises(AssertionError):
                P.check_pca_mode(t, cfg)
            P.check_pca_mode(t, dict(cfg, pca_fit="first_batch"))


if __name__ == "__main__":
    unittest.main()
