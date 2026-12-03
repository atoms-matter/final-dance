"""Map ingest (preprocess.single_source) on small fake scenes shaped like the real Cartosat-3 deliveries: uppercase .TIF, overlapping scenes on
fractional grids with nodata margins, a scene in the next UTM zone, folders moved after the build, mixed data types. rasterio only.
  python -m unittest tests.test_map_ingest"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_xy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from nadirx import preprocess as PP  # noqa: E402

RES = 0.28


def ground(x, y):
    """The same fake terrain wherever a scene samples it (UTM 42N metres)."""
    return (400 + 150 * np.sin(x / 9.0) * np.cos(y / 13.0) + 80 * np.sin((x + y) / 41.0)).astype(np.uint16)


def scene(path, x0, y0, w, h, epsg=32642, margin=0, dtype="uint16"):
    """A scene sampling ground() on its own grid; `margin` px of nodata (0) on every side, as the deliveries have."""
    xs, ys = x0 + (np.arange(w) + 0.5) * RES, y0 - (np.arange(h) + 0.5) * RES
    X, Y = np.meshgrid(xs, ys)
    if epsg != 32642:       # sample the terrain at the same ground point, given in 42N metres
        gx, gy = warp_xy(f"EPSG:{epsg}", "EPSG:32642", X.ravel(), Y.ravel())
        X, Y = np.asarray(gx).reshape(X.shape), np.asarray(gy).reshape(Y.shape)
    a = ground(X, Y)
    if margin:
        a[:margin], a[-margin:], a[:, :margin], a[:, -margin:] = 0, 0, 0, 0
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype=dtype, crs=f"EPSG:{epsg}",
                       transform=from_origin(x0, y0, RES, RES), nodata=0) as d:
        d.write(a.astype(dtype), 1)


class Ingest(unittest.TestCase):
    def test_token_levels_allow_gaps_but_require_the_query_pca_width(self):
        import torch
        from coarse.common import mpp_of
        from nadirx.coarse import Coarse, token_levels

        with tempfile.TemporaryDirectory() as t:
            store = Path(t)
            pca = torch.zeros(768), torch.zeros(768, 128), None
            with self.assertRaisesRegex(FileNotFoundError, "No prepared token levels"):
                token_levels(store, pca)

            for level in (1, 3):
                directory = store / f"L{level}"
                directory.mkdir()
                (directory / "meta.json").write_text('{"C": 128}')
            coarse = Coarse.__new__(Coarse)
            coarse.cfg, coarse.log = {}, lambda message: None
            coarse._built = token_levels(store, pca)
            self.assertEqual(coarse.levels({"gsd": mpp_of(3), "h": 200}), (3, [3]))
            self.assertEqual(coarse.levels({"gsd": mpp_of(4), "h": 200}), (3, [3]))

            (store / "L3/meta.json").write_text('{"C": 64}')
            with self.assertRaisesRegex(ValueError, "64 token channels"):
                token_levels(store, pca)

    def test_token_checkpoint_is_fixed_across_preprocessing_stages(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            raster = root / "scene.tif"
            out = root / "preprocess"
            checkpoint = root / "weights.pt"
            checkpoint.write_bytes(b"first checkpoint")
            scene(raster, 805000.0, 3000000.0, 96, 96)
            PP.run(raster, out, {"maplora": checkpoint}, stage="prep", dev="cpu")
            renamed = checkpoint.rename(root / "same-weights.pt")
            PP.run(raster, out, {"maplora": renamed}, stage="prep", dev="cpu")
            renamed.write_bytes(b"other checkpoint")
            for stage in ("all", "build", "finish"):
                with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "MapLoRA checkpoint changed"):
                    PP.run(raster, out, {"maplora": renamed}, stage=stage, dev="cpu")
            from nadirx.coarse import Coarse
            with self.assertRaisesRegex(ValueError, "MapLoRA checkpoint does not match"):
                Coarse(dict(maplora=renamed, preprocess=out), dev="cpu")

    def test_resume_checks_map_inputs_before_reusing_map_outputs(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            raster = root / "scene.tif"
            out = root / "preprocess"
            out.mkdir()
            scene(raster, 805000.0, 3000000.0, 96, 96)
            log = lambda message: None
            source = PP.prep(raster, out, {}, log)
            self.assertEqual(PP.prep(raster, out, {}, log), source)
            stamp = (out / "map_inputs.json").read_bytes()
            stretch = (out / "coarse_lohi.json").read_bytes()

            with self.assertRaisesRegex(ValueError, "map files or stretch changed"):
                PP.prep(raster, out, {"local_stretch": {"block_m": 500}}, log)

            previous = raster.stat()
            with rasterio.open(raster, "r+") as dst:
                dst.write(np.full((96, 96), 900, dtype=np.uint16), 1)
            os.utime(raster, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000))
            for stage in ("all", "build", "finish"):
                with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "map files or stretch changed"):
                    PP.run(raster, out, {}, stage=stage, dev="cpu")
            self.assertEqual((out / "map_inputs.json").read_bytes(), stamp)
            self.assertEqual((out / "coarse_lohi.json").read_bytes(), stretch)

    def test_mosaic_zones_nodata_and_move(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            m, out = t / "data" / "map", t / "data" / "preprocess"
            m.mkdir(parents=True), out.mkdir(parents=True)
            x0, y0 = 805000.0, 3000000.0          # near the 42N / 43N boundary (72 E)
            scene(m / "A.TIF", x0, y0, 400, 300, margin=12)
            scene(m / "b.tif", x0 + 250.37 * RES, y0 - 40.61 * RES, 400, 300, margin=12)       # overlaps A, fractional grid offset
            gx, gy = warp_xy("EPSG:32642", "EPSG:32643", [x0 + 600 * RES], [y0 + 10 * RES])
            scene(m / "c.tiff", float(gx[0]), float(gy[0]), 300, 300, epsg=32643)                # next zone, east of A and b
            files = PP.map_files(m)
            self.assertEqual([Path(f).name for f in files], ["A.TIF", "b.tif", "c.tiff"])
            src = PP.single_source(files, out, log=lambda s: None)
            self.assertTrue(src.endswith("map.vrt"))
            with rasterio.open(src) as v:
                self.assertEqual(v.crs.to_epsg(), 32642)
                a = v.read(1)
                # inside A, where b's margin (nodata) overlaps A's valid pixels: A's values, not 0
                r, c = 40 + 6, 250 + 6      # in b's top-left margin, inside A's valid area
                xs, ys = v.transform * (c + 0.5, r + 0.5)
                self.assertGreater(a[r, c], 0)
                self.assertLessEqual(abs(int(a[r, c]) - int(ground(np.array(xs), np.array(ys)))), 40)
                # inside c (warped from 43N): the same terrain within the bilinear error
                px, py = warp_xy("EPSG:32643", "EPSG:32642", [float(gx[0]) + 150 * RES], [float(gy[0]) - 150 * RES])     # c's centre
                rr, cc = v.index(float(px[0]), float(py[0]))
                xs, ys = v.transform * (cc + 0.5, rr + 0.5)
                self.assertGreater(a[rr, cc], 0)
                self.assertLessEqual(abs(int(a[rr, cc]) - int(ground(np.array(xs), np.array(ys)))), 40)
                ref = a.copy()
            # move both folders together (PARAM -> Jetson): the VRT and the relative paths still resolve
            shutil.move(str(t / "data"), str(t / "moved"))
            json.dump(dict(src=src, src_rel=os.path.relpath(src, out)), open(t / "moved" / "preprocess" / "source.json", "w"))
            j = json.load(open(t / "moved" / "preprocess" / "source.json"))
            self.assertFalse(Path(j["src"]).exists())
            moved = (t / "moved" / "preprocess" / j["src_rel"]).resolve()
            with rasterio.open(moved) as v:
                np.testing.assert_array_equal(v.read(1), ref)

    def test_mixed_types_fail(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            scene(t / "a.tif", 805000.0, 3000000.0, 50, 50)
            scene(t / "b.tif", 805010.0, 3000000.0, 50, 50, dtype="uint8")
            with self.assertRaises(AssertionError):
                PP.single_source(PP.map_files(t), t, log=lambda s: None)

    def test_one_plain_file_is_used_as_is(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            scene(t / "only.tif", 805000.0, 3000000.0, 50, 50)
            self.assertEqual(PP.single_source(PP.map_files(t), t, log=lambda s: None), str(t / "only.tif"))


if __name__ == "__main__":
    unittest.main()
