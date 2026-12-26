"""The 5 Dec audit's code fixes on the cleaned engine (AUDIT/review/02_funny.md; plan: audit defects round 2), one test class per fix.
CPU, fake map and fake extractor where weights would be needed.   python -m unittest tests.test_audit_fix2"""
import csv
import json
import math
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "fine_bs"), str(ROOT / "fine_bs" / "scripts")]
from coarse import common as CM, photo as PH  # noqa: E402
from coarse.rankers import dino_tokens as PL  # noqa: E402

D1D2 = Path(os.environ.get("AUDIT_META", "/home/adios/Documents/CLG-Stuff/InterIIT Tech 15.0/AUDIT/review/03_bugfix_param/runs"))


class Scene:
    """3.1 x 2.3 km of smooth fake terrain with a blank corner (zero = no data)."""
    b = SimpleNamespace(left=500000.0, right=503100.0, bottom=4000000.0, top=4002300.0)

    def window(self, x, y, px, mpp):
        xs, ys = x + (np.arange(px) + 0.5) * mpp, y - (np.arange(px) + 0.5) * mpp
        X, Y = np.meshgrid(xs, ys)
        a = 128 + 60 * np.sin(X / 37.0) * np.cos(Y / 53.0) + 40 * np.sin((X + Y) / 211.0)
        valid = ~((X < 500400) & (Y > 4002000)) & (X <= self.b.right) & (Y >= self.b.bottom)
        return (np.clip(a, 1, 255) * valid).astype(np.uint8)[None], valid


class BlankTop(Scene):
    """The fake map with its whole top 300 m blank (as d1's top edge): the first 32 reads see nothing but fill."""

    def window(self, x, y, px, mpp):
        a, valid = super().window(x, y, px, mpp)
        Y = y - (np.arange(px) + 0.5) * mpp
        keep = (Y < self.b.top - 300)[:, None]
        return (a * keep).astype(np.uint8), valid & keep


class Ext:
    """Stands in for Dino: per cell, 8 channels from the window's pixels alone, so a read's tokens never depend on its batch."""
    win, cell, keep, dev = 322, 14, 12, "cpu"
    n = win // cell

    def __call__(self, a, valid=None, ring=None):
        x = a.float() / 255
        f = torch.cat([F.avg_pool2d(x ** p, self.cell) for p in (1, 2, 3, 4)] + [F.max_pool2d(x, self.cell), -F.max_pool2d(-x, self.cell),
                       F.avg_pool2d(x.roll(3, -1), self.cell), F.avg_pool2d(x.roll(5, -2), self.cell)], 1)
        return {"v8": f}


class Small(unittest.TestCase):
    """dims 4 (8 fake channels, so the PCA has components) and 24-token chunks (several bands on the small map)."""

    def setUp(self):
        self.dims = PL.DEFAULTS["dims"]
        PL.DEFAULTS["dims"] = 4
        PL.Store.CHUNK = 24

    def tearDown(self):
        PL.DEFAULTS["dims"] = self.dims
        PL.Store.CHUNK = 144


def _real_mean(sc, ext, mpp):
    xy = PL.pca_reads(sc, ext, mpp, 10 ** 6)
    toks = []
    for x, y in xy:
        a, v = sc.window(x, y, ext.win, mpp)
        t = ext(torch.from_numpy(a)[None])["v8"][0].permute(1, 2, 0).flatten(0, 1)
        val = F.avg_pool2d(torch.from_numpy(v.astype(np.float32))[None, None], ext.cell)[0, 0].flatten()
        toks.append(t[val >= PL.CELL_VALID])
    return torch.cat(toks).mean(0)


class PcaFit(Small):
    """Fix 1 (P4.5): map_wide fits on real ground across the map; the old first_batch fit sees only the first 32 reads (blank here)."""

    def test_map_wide_ignores_blank(self):
        sc, ext, mpp = BlankTop(), Ext(), PL.mpp_of(0)
        pca, info = PL.fit_map_pca(sc, ext, mpp, 4, "v8", log=lambda m: None)
        self.assertEqual(info["mode"], "map_wide")
        self.assertGreater(info["real_ground_share"], 0.3)
        self.assertEqual(PL.first_batch_share(sc, ext, mpp), 0.0)
        first = {}
        next(PL.read_rows(sc, ext, mpp, 4, first, 0, "v8"))
        real = _real_mean(sc, ext, mpp)
        self.assertLess((pca[0] - real).norm(), 0.2 * (first["v8"][0] - real).norm())

    def test_deterministic(self):
        sc, ext, mpp = BlankTop(), Ext(), PL.mpp_of(0)
        a, _ = PL.fit_map_pca(sc, ext, mpp, 4, "v8", log=lambda m: None)
        torch.rand(5)
        b, _ = PL.fit_map_pca(sc, ext, mpp, 4, "v8", log=lambda m: None)
        self.assertTrue(PL.same_pca(a, b))


class CanonicalSigns(unittest.TestCase):
    """Fix 26: the map-wide PCA's components get a canonical sign (largest entry positive), so a sign flip between machines cannot change the store."""

    def test_signs(self):
        V = torch.randn(32, 6)
        a = PL.canonical_signs((torch.zeros(32), V, None))[1]
        b = PL.canonical_signs((torch.zeros(32), V * torch.tensor([1, -1, 1, -1, -1, 1.0]), None))[1]
        self.assertTrue(torch.equal(a, b))
        self.assertTrue((a.gather(0, a.abs().argmax(0, keepdim=True)) > 0).all())
        self.assertIsNone(PL.canonical_signs((torch.zeros(4), None, None))[1])


class Resume(Small):
    """Fix 12 (A.new1): a level interrupted after its first band, then resumed through preprocess.stock_pcas, equals one built in one go."""

    def test_interrupted_equals_whole(self):
        from nadirx import preprocess as PP
        sc, ext, log, lev = Scene(), Ext(), (lambda m: None), 0
        with tempfile.TemporaryDirectory() as t:
            one, two = Path(t) / "a" / "tokens_stock" / "L0", Path(t) / "b" / "tokens_stock" / "L0"
            torch.manual_seed(42)
            PL.Store.write(one, sc, ext, lev, {}, 0, log, "v8")
            real_rows, calls = PL.read_rows, [0]

            def dying(*a, **k):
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
            self.assertTrue((two / "pca.pt").exists())
            torch.manual_seed(7)
            pcas = PP.stock_pcas(Path(t) / "b", "cpu")
            pcas = {"v8": pcas[PL.DEFAULTS["facet"]]}
            PL.Store.write(two, sc, ext, lev, pcas, 0, log, "v8")
            names = sorted(p.name for p in one.glob("*.npy"))
            self.assertEqual(names, sorted(p.name for p in two.glob("*.npy")))
            for nm in names:
                np.testing.assert_array_equal(np.load(one / nm), np.load(two / nm), nm)
            self.assertEqual(json.load(open(one / "meta.json")), json.load(open(two / "meta.json")))


class SplitStock(Small):
    """Fix 9 (P7.1): with the map-wide PCA, a split build equals the whole build; first_batch still refuses a split."""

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
            with self.assertRaises(AssertionError):
                PL.Store.write(Path(t) / "three", sc, ext, lev, {}, 0, log, "v8", bands=[0])


def _save(d, pca):
    d.mkdir(parents=True, exist_ok=True)
    PL.save_pca(d / "pca.pt", pca)


class StorePca(unittest.TestCase):
    """Fixes 13 / 14: preprocess.stock_pcas and Coarse.store_pca take the root PCA (map_wide) or the lowest level by number, and the runtime
    refuses a store whose levels hold different PCAs; a store keeps one PCA mode."""

    def test_order_root_and_mixed(self):
        import nadirx.coarse as NC
        from nadirx import preprocess as PP
        a = (torch.zeros(8), torch.eye(8)[:, :4], None)
        b = (torch.ones(8), torch.eye(8)[:, :4], None)
        with tempfile.TemporaryDirectory() as t:
            st = Path(t) / "tokens_stock"
            _save(st / "L10", b)
            _save(st / "L2", a)
            got = PP.stock_pcas(Path(t), "cpu")[PL.DEFAULTS["facet"]]
            self.assertTrue(PL.same_pca(got, a))                 # L2 before L10 (sorted names put L10 first)
            me = SimpleNamespace(store=st, log=lambda m: None)
            with self.assertRaises(AssertionError):              # L2 and L10 differ: mixed PCA spaces
                NC.Coarse.store_pca(me, "cpu")
            _save(st / "L10", a)
            self.assertTrue(PL.same_pca(NC.Coarse.store_pca(me, "cpu"), a))
            PL.save_pca(st / "pca.pt", a)                         # map_wide root PCA preferred, levels checked against it
            self.assertTrue(PL.same_pca(PP.stock_pcas(Path(t), "cpu")[PL.DEFAULTS["facet"]], a))

    def test_mode_guard(self):
        from nadirx import preprocess as PP
        with tempfile.TemporaryDirectory() as t:
            st = Path(t) / "tokens_stock" / "L0"
            st.mkdir(parents=True)
            (st / "band_0.done").write_text("")
            PP.check_pca_mode(Path(t), dict(pca_fit="first_batch"))
            with self.assertRaises(AssertionError):
                PP.check_pca_mode(Path(t), dict(pca_fit="map_wide"))


class Nms(unittest.TestCase):
    """Fix 4: nms_round round gives the cell count nearest 128 m (old floor keeps int()); every ranker uses common.nms_cells."""

    def tearDown(self):
        CM.NMS["mode"] = "floor"

    def test_cells(self):
        s10 = 14 * 0.5 * 1.25 ** 10          # L10 token size, 65.2 m
        self.assertEqual(CM.nms_cells(s10), 1)
        CM.NMS["mode"] = "round"
        self.assertEqual(CM.nms_cells(s10), 2)
        self.assertEqual(CM.nms_cells(14 * 0.5 * 1.25 ** 17), 1)
        for lev in range(18):
            s = 14 * 0.5 * 1.25 ** lev
            self.assertEqual(CM.nms_cells(s), max(1, round(128 / s)))

    def test_every_ranker(self):
        import inspect
        from coarse.rankers import cfog, cfog_lean_v2, descriptors
        from nadirx import search_v2
        for m in (cfog, cfog_lean_v2, descriptors, PL, search_v2):
            src = inspect.getsource(m)
            self.assertNotIn("int(HIT_M", src, m.__name__)
            self.assertNotIn("int(CF.HIT_M", src, m.__name__)
            self.assertIn("nms_cells(", src, m.__name__)


class CaptureExt(Ext):
    seen = []

    def __call__(self, a, valid=None, ring=None):
        CaptureExt.seen.append(a.clone())
        return super().__call__(a)


class Inversion(unittest.TestCase):
    """Fix 3: with invert_photo_only an inverted version keeps the blank border 0; without (old) the border becomes 255."""

    def _run(self, flag):
        CaptureExt.seen = []
        loc = PL.Locator(CaptureExt(), {"v8": (torch.zeros(8), None, None)}, "v8", "cpu", dict(invert_photo_only=flag, drop_blank=1))
        canvas = np.full((28, 28), 100, np.uint8)
        mask = np.zeros((28, 28), bool)
        mask[7:21, 7:21] = True
        canvas[~mask] = 0
        loc._embed([(canvas, mask, True), (canvas, mask, False)])
        return CaptureExt.seen[0][:, 0].numpy(), mask

    def test_border(self):
        new, mask = self._run(True)
        self.assertTrue((new[0][~mask] == 0).all() and (new[0][mask] == 155).all())
        self.assertTrue((new[1] == np.where(mask, 100, 0)).all())
        old, _ = self._run(False)
        self.assertTrue((old[0][~mask] == 255).all() and (old[0][mask] == 155).all())


class CropScale(unittest.TestCase):
    """Fix 5: crop_scale locator sizes the sweep crop for 1.07 and the reported-only crop for 1.0; defaults (old) 1.2075 for both."""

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
            for loc in (sweep, rep):
                NC.Coarse._crop(me, {}, 5, 0.0, 0.0, loc)
        finally:
            NC.reach, NC.load_crop = real_reach, real_load
        return seen

    def test_tops(self):
        self.assertEqual(self._tops("defaults"), [1.2075] * 2)
        self.assertEqual(self._tops("locator"), [1.07, 1.0])


def _png(path, a):
    cv2.imwrite(str(path), a.astype(np.uint16))


CAM = dict(cam_fx=200.0, cam_fy=200.0, cam_cx=160.0, cam_cy=128.0, cam_k1=-0.2, cam_k2=0.05, cam_k3=0.0, cam_p1=0.0, cam_p2=0.0)


class LocateGuard(unittest.TestCase):
    """Bank guard: a failing desc or CFOG ranker costs that ranker, not the frame (it used to raise out of Coarse.locate -> engine error)."""

    def _locate(self, desc_raises=False, cfog_raises=False):
        import nadirx.coarse as NC

        class Desc:
            def locate(self, *a, **k):
                if desc_raises:
                    raise FileNotFoundError("bank/512/meta.json")
                return {n: ([(0.0, 0.0)], 1.0) for n in ("boq", "megaloc", "desc")}

        class Cf:
            def locate(self, *a, **k):
                if cfog_raises:
                    raise RuntimeError("cfog/pan_4 damaged")
                return {n: ([(0.0, 0.0)], 1.0) for n in NC.EDGE}
        real = NC._at_level
        NC._at_level = lambda *a, **k: dict(searched=[(0.0, 0.0)], z_searched=7.0, reported=[(0.0, 0.0)], z_reported=7.0,
                                             hyp=dict(dyaw=0.0, dscale=1.0, inverted=False))
        with tempfile.TemporaryDirectory() as t:
            _png(Path(t) / "f.png", np.random.default_rng(0).integers(1000, 5000, (256, 320)))
            cfg = dict(rank1_fusion_below_z=4.0, looks_m=160.0, looks_dirs=[[1, 1], [1, -1], [-1, 1], [-1, -1]], looks_top_z=6.1, flat_tau=4.13)
            me = SimpleNamespace(cfg=cfg, dev="cpu", log=lambda m: None, desc=Desc(), cf=Cf(), scene=SimpleNamespace(north_az=lambda la, lo: 0.0),
                                 bank=Path("/x"), cfog_dir=Path("/x"), loc_sweep=None, loc_rep=None, ext=SimpleNamespace(cell=14),
                                 levels=lambda f: (5, [5]), _crop=lambda *a: object())
            me._ranker_failed = lambda *a: NC.Coarse._ranker_failed(me, *a)
            f = dict(gsd=1.0, h=200.0, lat=19.0, lon=73.0, path=str(Path(t) / "f.png"),
                     cam=dict(CAM, yaw=0.0, pitch=0.0, roll=0.0))
            try:
                return NC.Coarse.locate(me, f, 0.0, 0.0, on_tokens=lambda sweep: None)
            finally:
                NC._at_level = real

    def test_desc_failure(self):
        out = self._locate(desc_raises=True)
        self.assertEqual(out["lists"]["desc"], [])
        self.assertIn("FileNotFoundError", out["desc_error"])
        self.assertTrue(out["q1"])

    def test_cfog_failure(self):
        out = self._locate(cfog_raises=True)
        self.assertEqual(out["lists"]["cfog_fine"], [])
        self.assertIn("damaged", out["cfog_error"])
        self.assertTrue(out["q1"])

    def test_healthy_unchanged(self):
        out = self._locate()
        self.assertNotIn("desc_error", out)
        self.assertNotIn("cfog_error", out)


class BankStartup(unittest.TestCase):
    """Fixes 14 / 27: Coarse.check_bank names the manifest's sides that have no meta.json and says each side's dtype."""

    def test_missing_and_dtype(self):
        import nadirx.coarse as NC
        with tempfile.TemporaryDirectory() as t:
            pre = Path(t)
            (pre / "manifest.json").write_text(json.dumps(dict(sides=[256, 512])))
            (pre / "bank" / "256").mkdir(parents=True)
            (pre / "bank" / "256" / "meta.json").write_text("{}")
            np.save(pre / "bank" / "256" / "boq_0_0.npy", np.zeros((4, 4), np.float16))
            said = []
            me = SimpleNamespace(bank=pre / "bank", log=said.append)
            self.assertEqual(NC.Coarse.check_bank(me, pre), [512])
            self.assertTrue(any("BANK MISSING" in s for s in said))
            self.assertTrue(any("not int8" in s for s in said))


class Bmm32(unittest.TestCase):
    """Fix 18: on the GPU path an out-of-memory error is raised (not taken as a missing op), and a missing op is said once."""

    def test_paths(self):
        from coarse.rankers import tokcorr_v2 as TC
        real = torch.bmm
        a = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
        me = SimpleNamespace(out32_ok=True)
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
    """Fix 17: what does not switch on is kept in pipe.speed_v2_failed (and so in every frame's debug)."""

    def test_recorded(self):
        import nadirx.coarse as NC
        from nadirx import speed_v2
        a0, mf = NC._at_level, PL.MapFFT
        pipe = SimpleNamespace(dev="cpu", fine=None, coarse=None)
        try:
            speed_v2.install(pipe, log=lambda m: None)
            self.assertTrue(any(x.startswith(("rerank:", "cfog:", "loftr:", "verify:")) for x in pipe.speed_v2_failed))
        finally:
            NC._at_level, PL.MapFFT = a0, mf


class LevelArgument(unittest.TestCase):
    """Fix 20: _at_level passes the level to the locator and never swaps PL.level_of (an early-fine thread could see the swapped one)."""

    def test_no_swap(self):
        import nadirx.coarse as NC
        orig, seen = PL.level_of, []

        class Loc:
            def locate(self, f, scene, st, px, py, level=None):
                seen.append((level, PL.level_of is orig))
                return {}
        stop = threading.Event()
        watch = []
        t = threading.Thread(target=lambda: [watch.append(PL.level_of is orig) for _ in iter(lambda: stop.is_set(), True)])
        t.start()
        for lev in (3, 9, 12):
            NC._at_level(Loc(), dict(gsd=1.0), None, None, 0.0, 0.0, lev)
        stop.set()
        t.join()
        self.assertEqual(seen, [(3, True), (9, True), (12, True)])
        self.assertTrue(all(watch))

    def test_mpp_from_level(self):
        import inspect
        self.assertIn("level_of(f[\"gsd\"]) if level is None else level", inspect.getsource(PL.Locator.locate))


class Veto(unittest.TestCase):
    """Fixes 6 / 7: ambiguity_rivals_ok reaches every veto; veto_looks_not_rivals keeps a z >= looks_top_z coarse answer on a fine veto."""

    def test_withdraws(self):
        from nadirx.pipeline import veto_withdraws
        cfg = dict(looks_top_z=6.1)
        self.assertTrue(veto_withdraws(cfg, 7.0))                         # old: always
        cfg["veto_looks_not_rivals"] = True
        self.assertFalse(veto_withdraws(cfg, 7.0))
        self.assertTrue(veto_withdraws(cfg, 5.0))                         # below looks_top_z, q1 holds other places: the veto stands
        self.assertTrue(veto_withdraws(cfg, None))

    def test_rivals_ok_default(self):
        import inspect
        from nadir import ir_engine as IE
        src = inspect.getsource(IE.Engine)
        i = src.index("def ambiguous(b, rivals_ok=None)")
        self.assertIn('rivals_ok = bool(self.cfg.get("ambiguity_rivals_ok"))', src[i:i + 400])
        self.assertIn("(rivals_ok and not c.get(\"ok\"))", src[i:i + 900])


def _cam(yaw=30.0, pitch=0.0, roll=0.0):
    return dict(CAM, yaw=yaw, pitch=pitch, roll=roll)


def _clipped(cam, h, mpp, exact):
    """Share of the photo's pixels that fall outside the canvas (counted on a ones image)."""
    PH.SETTINGS["canvas_exact"] = exact
    try:
        img = np.full((256, 320), 200, np.uint8)
        canvas, mask = PH.rectify(img, cam, h, mpp, 0.0, 14)
        fx = cam["cam_fx"]
        ft = h / mpp
        full = 256 * 320 * (ft / fx) ** 2       # photo area on the ground at nadir scale (exact for pitch = roll = 0)
        return mask.sum(), full, canvas.shape[0]
    finally:
        PH.SETTINGS["canvas_exact"] = False


class CanvasExact(unittest.TestCase):
    """Fix 8: canvas_exact sizes the canvas from the projected photo corners, so no tilted photo is cut; with it off, the old size."""

    def test_corners_inside(self):
        rng = np.random.default_rng(42)
        for _ in range(200):
            cam = _cam(rng.uniform(0, 360), rng.normal(0, 12), rng.normal(0, 12))
            h, mpp = float(rng.uniform(100, 2500)), 0.5 * 1.25 ** int(rng.integers(0, 14))
            fx = cam["cam_fx"]
            K = np.array([[fx, 0, cam["cam_cx"]], [0, fx, cam["cam_cy"]], [0, 0, 1.0]])
            R = PH._rotation(cam, 0.0)
            ft = h / mpp
            PH.SETTINGS["canvas_exact"] = True
            try:
                N = PH.canvas_n(K, R, ft, fx, 320, 256, 14)
            finally:
                PH.SETTINGS["canvas_exact"] = False
            e = PH.exact_half(K, R, ft, 320, 256)
            if e is None:
                continue
            old = PH.canvas_n(K, R, ft, fx, 320, 256, 14)
            if N < int(math.ceil(PH.EXACT_CAP * old / 14)) * 14:     # not capped: every corner inside
                self.assertGreaterEqual(N / 2, e)

    def test_tilted_photo_not_cut(self):
        cam = _cam(37.0, 14.0, 9.0)
        old_mask, _, n_old = _clipped(cam, 300.0, 0.5 * 1.25 ** 3, False)
        new_mask, _, n_new = _clipped(cam, 300.0, 0.5 * 1.25 ** 3, True)
        self.assertGreater(new_mask, old_mask)          # the old canvas cut part of this tilted photo
        self.assertGreaterEqual(n_new, n_old)

    def test_data_frames(self):
        """0 % of the photo cut on every d1 and dev2 frame with canvas_exact (the old margin cut >1 % on 105 d1 / 180 dev2 frames)."""
        for s in ("d1", "dev2"):
            p = D1D2 / s / "metadata.csv"
            if not p.exists():
                self.skipTest(f"no {p}")
            cut_old = cut_new = 0
            for r in csv.DictReader(open(p)):
                cam = {k: float(r[k]) for k in CAM}
                cam.update(yaw=float(r["yaw"]), pitch=float(r["pitch"]), roll=float(r["roll"]))
                K = np.array([[cam["cam_fx"], 0, cam["cam_cx"]], [0, cam["cam_fx"], cam["cam_cy"]], [0, 0, 1.0]])
                R = PH._rotation(cam, 0.0)
                h = max(float(r["alt"]), 50.0)
                mpp = PL.mpp_of(CM.level_of(h / cam["cam_fx"]))
                ft = h / mpp
                e = PH.exact_half(K, R, ft, 2 * cam["cam_cx"], 2 * cam["cam_cy"])
                if e is None:
                    continue
                old = PH.canvas_n(K, R, ft, cam["cam_fx"], 2 * cam["cam_cx"], 2 * cam["cam_cy"], 14)
                PH.SETTINGS["canvas_exact"] = True
                try:
                    new = PH.canvas_n(K, R, ft, cam["cam_fx"], 2 * cam["cam_cx"], 2 * cam["cam_cy"], 14)
                finally:
                    PH.SETTINGS["canvas_exact"] = False
                cut_old += old / 2 < e
                cut_new += new / 2 < e
            print(f"\n{s}: frames with a corner outside the canvas: old {cut_old}, canvas_exact {cut_new}")
            self.assertEqual(cut_new, 0)


class Antialias(unittest.TestCase):
    """Fix 9: shrinking with canvas_antialias averages a fine pattern (as a box filter would); the old warp aliases it."""

    def test_checkerboard(self):
        img = ((np.indices((256, 320)).sum(0) % 2) * 255).astype(np.uint8)     # 1-pixel checkerboard: its true local mean is 127.5 everywhere
        h, mpp = 100.0, 2.0                              # ft / fx = 0.25: a 4x shrink
        for yaw in (0.0, 17.0, 45.0):
            out = {}
            for flag in (False, True):
                PH.SETTINGS["canvas_antialias"] = flag
                try:
                    c, m = PH.rectify(img, _cam(yaw), h, mpp, 0.0, 14)
                finally:
                    PH.SETTINGS["canvas_antialias"] = False
                inner = c[cv2.erode(m, np.ones((5, 5), np.uint8)).astype(bool)]      # away from the photo's edge
                out[flag] = float(np.abs(inner.astype(float) - 127.5).mean())        # mean distance from the true local mean
            self.assertLess(out[True], 8, yaw)                                       # area-filtered: close to 127.5 everywhere
            self.assertGreater(out[False], 4 * out[True], yaw)                       # the old warp aliases (constant 0 / 255 or moire)


class ValidMask(unittest.TestCase):
    """Fix 10: with valid_from_mask, true zero counts inside the photo stay photo (stretch and canvas mask); the old rule drops them."""

    def test_true_zeros(self):
        with tempfile.TemporaryDirectory() as t:
            a = np.random.default_rng(1).integers(2000, 6000, (256, 320))
            a[100:140, 150:200] = 0                        # a cold patch reading exactly 0
            _png(Path(t) / "z.png", a)
            cam = _cam(0.0)
            PH.SETTINGS["valid_from_mask"] = True
            try:
                img = PH.load_frame(Path(t) / "z.png", cam)
                self.assertIsNotNone(img.valid)
                self.assertTrue(img.valid[115:125, 165:185].all())      # the zero patch is photo
                c, m = PH.rectify(img, cam, 200.0, 1.0, 0.0, 14)
            finally:
                PH.SETTINGS["valid_from_mask"] = False
            old = PH.load_frame(Path(t) / "z.png", cam)
            self.assertIsInstance(old, np.ndarray)
            self.assertFalse(hasattr(old, "valid") and old.valid is not None)


class Dem(unittest.TestCase):
    """Fix 15: missing DEM tiles stop preprocessing (require_dem, default on); require_dem false only logs; a built DEM is reused."""

    def test_require(self):
        from nadirx import preprocess as PP
        with tempfile.TemporaryDirectory() as t:
            said = []
            with self.assertRaises(RuntimeError):
                PP.dem_stage("map.tif", Path(t), dict(dem_src=str(Path(t) / "nope")), said.append)
            self.assertIsNone(PP.dem_stage("map.tif", Path(t), dict(dem_src=str(Path(t) / "nope"), require_dem=False), said.append))
            self.assertTrue(any("DEM OFF" in s for s in said))

    def test_built_reused(self):
        from nadirx import dem as DM, preprocess as PP
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "dem"
            d.mkdir()
            (d / "dem.json").write_text(json.dumps(dict(coverage_map=1.0)))
            PP._mark(d / DM.OUT_NAME)
            rep = PP.dem_stage("map.tif", Path(t), dict(dem_src=None), lambda m: None)
            self.assertEqual(rep["coverage_map"], 1.0)


class NonUtm(unittest.TestCase):
    """Fix 22: a map file in EPSG:4326 is warped to its UTM zone instead of stopping preprocessing."""

    def test_warp(self):
        import rasterio
        from rasterio.transform import from_origin
        from nadirx import preprocess as PP
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "ll.tif"
            a = np.random.default_rng(0).integers(1, 2000, (200, 200)).astype(np.uint16)
            with rasterio.open(f, "w", driver="GTiff", width=200, height=200, count=1, dtype="uint16", crs="EPSG:4326",
                               transform=from_origin(73.0, 19.2, 0.0001, 0.0001), nodata=0) as d:
                d.write(a, 1)
            src = PP.single_source([str(f)], Path(t), log=lambda m: None)
            with rasterio.open(src) as s:
                self.assertEqual(s.crs.to_epsg(), 32643)     # 73 E, 19 N: UTM 43N


class Determinism(Small):
    """Fix 26: two builds of the same small map write identical token files (fixed seeds; map-wide PCA with its own seed)."""

    def test_two_builds(self):
        from nadirx import preprocess as PP
        sc, ext, log = BlankTop(), Ext(), (lambda m: None)
        with tempfile.TemporaryDirectory() as t:
            outs = []
            for k in range(2):
                PP.deterministic()
                pca, _ = PL.fit_map_pca(sc, ext, PL.mpp_of(0), 4, "v8", log=log)
                torch.rand(k + 3)
                d = Path(t) / f"b{k}"
                PL.Store.write(d, sc, ext, 0, {"v8": pca}, 0, log, "v8")
                outs.append(d)
            for nm in sorted(p.name for p in outs[0].glob("*.npy")):
                np.testing.assert_array_equal(np.load(outs[0] / nm), np.load(outs[1] / nm), nm)


class Config(unittest.TestCase):
    """Every new key is known to the cleaned engine's strict config loader, and its default is the old behaviour."""

    def test_keys(self):
        from nadirx import config as C
        d = C.DEFAULTS
        self.assertEqual((d["invert_photo_only"], d["nms_round"], d["crop_scale"], d["canvas_exact"], d["canvas_antialias"], d["valid_from_mask"],
                          d["veto_looks_not_rivals"], d["pca_fit"]), (False, "floor", "defaults", False, False, False, False, "first_batch"))
        self.assertIn("ambiguity_rivals_ok", C.FINE_OVER)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "c.json"
            p.write_text(json.dumps(dict(nms_round="round", fine_over=dict(ambiguity_rivals_ok=True))))
            self.assertEqual(C.load(str(p))["nms_round"], "round")


if __name__ == "__main__":
    unittest.main()
