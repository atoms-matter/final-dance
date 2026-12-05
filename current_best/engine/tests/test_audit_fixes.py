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


class Nms(unittest.TestCase):
    """Fix 10: round gives the cell count nearest 128 m; floor (old) keeps int()."""

    def test_cells(self):
        from coarse.common import nms_cells
        s10 = 14 * 0.5 * 1.25 ** 10          # L10 token size, 65.2 m
        self.assertEqual(nms_cells(s10), 1)
        self.assertEqual(nms_cells(s10, "round"), 2)
        self.assertEqual(nms_cells(7.0), nms_cells(7.0, "floor"))
        self.assertEqual(nms_cells(14 * 0.5 * 1.25 ** 17, "round"), 1)


class CaptureExt(Ext):
    """Ext that keeps the canvases it was given."""
    seen = []

    def __call__(self, a, valid=None, ring=None):
        CaptureExt.seen.append(a.clone())
        return super().__call__(a)


class Inversion(unittest.TestCase):
    """Fix 5: with invert_photo_only, an inverted version keeps the blank border 0; without (old), the border becomes 255."""

    def _run(self, flag):
        CaptureExt.seen = []
        loc = PL.Locator(CaptureExt(), {"v8": (torch.zeros(8), None, None)}, "v8", "cpu", dict(invert_photo_only=flag, drop_blank=None))
        canvas = np.full((28, 28), 100, np.uint8)
        mask = np.zeros((28, 28), bool)
        mask[7:21, 7:21] = True
        canvas[~mask] = 0
        loc._embed([(canvas, mask, True), (canvas, mask, False)])
        return CaptureExt.seen[0][:, 0].numpy(), mask

    def test_border(self):
        new, mask = self._run(True)
        self.assertTrue((new[0][~mask] == 0).all() and (new[0][mask] == 155).all())
        self.assertTrue((new[1] == np.where(mask, 100, 0)).all())         # the normal version is untouched
        old, _ = self._run(False)
        self.assertTrue((old[0][~mask] == 255).all() and (old[0][mask] == 155).all())


class CropScale(unittest.TestCase):
    """Fix 6: crop_scale locator sizes the sweep crop for 1.07 and the reported-only crop for 1.0; defaults (old) 1.2075 for both."""

    def _tops(self, mode):
        import nadirx.coarse as NC
        seen = []
        real_reach, real_load = NC.reach, NC.load_crop
        NC.reach = lambda f, mpp, cell, top: seen.append(round(top, 4)) or 0.0
        NC.load_crop = lambda *a, **k: None
        try:
            me = SimpleNamespace(cfg=dict(crop_scale=mode), ext=SimpleNamespace(cell=14), store=Path("/nonexistent"), dev="cpu")
            sweep = PL.Locator(Ext(), {}, "v8", "cpu", NC.SWEEP)
            rep = PL.Locator(Ext(), {}, "v8", "cpu", dict(search="off"))
            for loc in (sweep, rep, None):
                NC.Coarse._crop(me, {}, 5, 0.0, 0.0, {}, loc)
        finally:
            NC.reach, NC.load_crop = real_reach, real_load
        return seen

    def test_tops(self):
        self.assertEqual(self._tops("defaults"), [1.2075] * 3)
        self.assertEqual(self._tops("locator"), [1.07, 1.0, 1.2075])     # no locator (search86) keeps the 86-version grid


class FusionGlobals(unittest.TestCase):
    """Fix 11: wrrf passes depth 20 / n_out 30 and leaves the fusion module's values alone."""

    def test_wrrf(self):
        import nadirx.coarse as NC
        from coarse import fusion
        d0, n0 = fusion.DEPTH, fusion.N_OUT
        ans = {k: [(i * 1000.0, 0.0) for i in range(40)] for k in NC.EDGE + ("desc",)}
        out = NC.wrrf(ans, [(i * 1000.0, 0.0) for i in range(40)], 1.0, 512)
        self.assertEqual((fusion.DEPTH, fusion.N_OUT), (d0, n0))
        self.assertEqual(len(out), 20)       # depth 20 voters, so 20 distinct spots (n_out 30 is not reached)


class LocateFixes(unittest.TestCase):
    """Fixes 3, 4, 12 inside Coarse.locate, with a stand-in coarse object: a failing bank costs the ranker not the frame; desc / CFOG get the
    sweep's dyaw only with desc_cfog_heading sweep; early fine is skipped below rank1_fusion_below_z only with early_fine_skip_low_z."""

    def _locate(self, cfg, desc_raises=False, z=3.0):
        import nadirx.coarse as NC
        calls = {}

        class Desc:
            def locate(self, *a, dyaw=0.0, **k):
                calls["desc_dyaw"] = dyaw
                if desc_raises:
                    raise FileNotFoundError("bank/512/meta.json")
                return {"boq": ([(0.0, 0.0)], 1.0), "megaloc": ([(0.0, 0.0)], 1.0), "desc": ([(0.0, 0.0)], 1.0)}

        class Cf:
            def locate(self, *a, dyaw=0.0, **k):
                calls["cfog_dyaw"] = dyaw
                return {n: ([(0.0, 0.0)], 1.0) for n in NC.EDGE}
        real = NC._at_level
        NC._at_level = lambda *a, **k: dict(searched=[(0.0, 0.0)], z_searched=z, reported=[(0.0, 0.0)], z_reported=z,
                                             hyp=dict(dyaw=10.0, dscale=1.07, inverted=False))
        me = SimpleNamespace(cfg=dict(rank1_fusion_below_z=4.0, **cfg), dev="cpu", log=lambda m: None, shadow=[], desc=Desc(), cf=Cf(),
                             scene=None, bank=Path("/x"), cfog_dir=Path("/x"), loc_sweep=None, loc_rep=None,
                             levels=lambda f: (5, [5]), _crop=lambda *a: object())
        f = dict(gsd=1.0, h=200.0, cam=dict(cam_cx=160.0, cam_fx=200.0, cam_fy=200.0))
        try:
            out = NC.Coarse.locate.__wrapped__(me, f, 0.0, 0.0, on_tokens=lambda sweep: calls.setdefault("early", True)) \
                if hasattr(NC.Coarse.locate, "__wrapped__") else NC.Coarse.locate(me, f, 0.0, 0.0, on_tokens=lambda sweep: calls.setdefault("early", True))
        finally:
            NC._at_level = real
        return out, calls

    def test_heading(self):
        out, calls = self._locate({})
        self.assertEqual((calls["desc_dyaw"], calls["cfog_dyaw"]), (0.0, 0.0))
        out, calls = self._locate(dict(desc_cfog_heading="sweep"))
        self.assertEqual((calls["desc_dyaw"], calls["cfog_dyaw"]), (10.0, 10.0))
        self.assertEqual(out["desc_cfog_dyaw"], 10.0)

    def test_bank_failure(self):
        out, calls = self._locate({}, desc_raises=True)
        self.assertEqual(out["lists"]["desc"], [])
        self.assertIn("FileNotFoundError", out["desc_error"])
        self.assertTrue(out["q1"])                       # the frame still has its Q1

    def test_early_fine(self):
        _, calls = self._locate({}, z=3.0)
        self.assertTrue(calls.get("early"))              # old: head start even at z 3
        out, calls = self._locate(dict(early_fine_skip_low_z=True), z=3.0)
        self.assertFalse(calls.get("early"))
        self.assertTrue(out["early_fine_skipped"])
        _, calls = self._locate(dict(early_fine_skip_low_z=True), z=6.0)
        self.assertTrue(calls.get("early"))


class BankStartup(unittest.TestCase):
    """Fix 3: Coarse.check_bank names the sides the altitude range needs that have no meta.json."""

    def test_missing_sides(self):
        import nadirx.coarse as NC
        from nadirx.preprocess import needed
        with tempfile.TemporaryDirectory() as t:
            sides = needed({})[1]
            (Path(t) / str(sides[0])).mkdir()
            (Path(t) / str(sides[0]) / "meta.json").write_text("{}")
            said = []
            me = SimpleNamespace(cfg={}, bank=Path(t), log=said.append)
            bad = NC.Coarse.check_bank(me)
            self.assertEqual(bad, sides[1:])
            self.assertTrue(said and "BANK MISSING" in said[0])


class Bmm32(unittest.TestCase):
    """Fix 8: on the GPU path an out-of-memory error is raised (not taken as a missing op), and a missing op is said once."""

    def test_paths(self):
        from coarse.rankers import tokcorr_v2 as TC
        real = torch.bmm
        a = SimpleNamespace(is_cuda=True)
        me = SimpleNamespace(out32_ok=True, impl="half_bf16", sdtype=torch.bfloat16, emulate_fp16_out=False)
        try:
            def oom(x, y, out_dtype=None):
                raise torch.OutOfMemoryError("CUDA out of memory")
            torch.bmm = oom
            with self.assertRaises(torch.OutOfMemoryError):
                TC.MapFFTv2._bmm32(me, a, a)
            self.assertTrue(me.out32_ok)

            def old_torch(x, y, out_dtype=None):
                if out_dtype is not None:
                    raise TypeError("bmm() got an unexpected keyword argument 'out_dtype'")
                return torch.ones(1)
            torch.bmm = old_torch
            TC.FALLBACK_LOG.clear()
            TC.MapFFTv2._bmm32(me, a, a)
            TC.MapFFTv2._bmm32(me, a, a)
            self.assertFalse(me.out32_ok)
            self.assertEqual(len(TC.FALLBACK_LOG), 1)
        finally:
            torch.bmm = real


class SpeedV2Failures(unittest.TestCase):
    """Fix 7: a version that fails to set up is recorded; a failed v2_corr makes v2_search use bmm instead of the failed version."""

    def test_failed_corr(self):
        import nadirx.coarse as NC
        from coarse.rankers import dino_tokens as PLm
        from nadirx import speed_v2
        a0, s0, mf = NC._at_level, NC._search_stoppable, PLm.MapFFT
        pipe = SimpleNamespace(dev="cpu", fine=None, coarse=None)
        try:
            speed_v2.install(pipe, dict(v2_corr="no_such_version", v2_search="exact"), log=lambda m: None)
            self.assertTrue(any(x.startswith("corr:") for x in pipe.speed_v2_failed))
            cells = {c.cell_contents for c in NC._at_level.__closure__ if isinstance(c.cell_contents, (str, type(None)))}
            self.assertNotIn("no_such_version", cells)
        finally:
            NC._at_level, NC._search_stoppable, PLm.MapFFT = a0, s0, mf


class YawPolarity(unittest.TestCase):
    """Fix 15: polarity_from 'yaw' no longer reads its state before it exists (UnboundLocalError on main)."""

    def test_source(self):
        import inspect
        src = inspect.getsource(PL.Locator.locate)
        i = src.index('if mode == "yaw":')
        self.assertNotIn("if pool:", src[i:i + 600])
        self.assertIn('state["pool"]', src[i:i + 600])


if __name__ == "__main__":
    unittest.main()
