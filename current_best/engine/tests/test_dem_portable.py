"""DEM provisioning (nadirx/dem.py, preprocess dem_stage, GroundHeight) on synthetic GeoTIFFs: no network, no real tiles.
python -m unittest tests/test_dem_portable.py   (needs rasterio)"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ENG = HERE.parent
sys.path[:0] = [str(ENG), str(ENG / "fine_bs")]
from nadir.dem_height import GroundHeight  # noqa: E402
from nadirx import dem as DM  # noqa: E402


def plane(lat, lon):
    return 300.0 + 400.0 * (lon - 71.0) - 250.0 * (lat - 27.0)


def write_tile(path, lat0, lon0, n=120, hole=None):
    """1 x 1 deg EPSG:4326 tile, SW corner (lat0, lon0), cell centres sampled from plane()."""
    import rasterio
    from rasterio.transform import from_origin
    d = 1.0 / n
    lats = lat0 + 1 - (np.arange(n) + 0.5) * d
    lons = lon0 + (np.arange(n) + 0.5) * d
    a = plane(lats[:, None], lons[None, :]).astype(np.float32)
    if hole:
        a[hole] = -32767.0
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(lon0, lat0 + 1, d, d), nodata=-32767.0) as o:
        o.write(a, 1)


def write_utm_map(path, lat, lon, side_m=6000.0):
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform
    zone = int((lon + 180) // 6) + 1
    crs = f"EPSG:{32600 + zone}"
    x, y = transform("EPSG:4326", crs, [lon], [lat])
    n = 60
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="uint16", crs=crs,
                       transform=from_origin(x[0] - side_m / 2, y[0] + side_m / 2, side_m / n, side_m / n)) as o:
        o.write(np.full((n, n), 500, np.uint16), 1)


class DemTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_tile_names(self):
        self.assertEqual(DM.tile_name(27, 71), "Copernicus_DSM_COG_10_N27_00_E071_00_DEM")
        self.assertEqual(DM.tile_name(-34, -118), "Copernicus_DSM_COG_10_S34_00_W118_00_DEM")
        self.assertEqual(DM.tile_url(27, 71).split("/")[-1], "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif")
        self.assertEqual(DM.tiles_for((71.5, 26.5, 72.5, 27.2)), [(26, 71), (26, 72), (27, 71), (27, 72)])

    def test_bilinear_plane_and_edges(self):
        write_tile(self.d / "t.tif", 27, 71)
        g = GroundHeight(self.d)
        for la, lo in ((27.3, 71.4), (27.5012, 71.2507), (27.99, 71.01)):
            self.assertAlmostEqual(g.ground(la, lo), plane(la, lo), delta=0.05)    # bilinear is exact for a plane between cell centres
        c = 0.5 / 120
        self.assertAlmostEqual(g.ground(27.999, 71.001), plane(28 - c, 71 + c), delta=0.05)      # outer half cell: the corner cell's value
        self.assertIsNone(g.ground(26.5, 71.5))                                    # outside every tile
        self.assertEqual(GroundHeight(self.d / "t.tif").ground(27.3, 71.4), g.ground(27.3, 71.4))     # one file works as root too

    def test_nodata_gives_none(self):
        write_tile(self.d / "t.tif", 27, 71, hole=(slice(50, 60), slice(50, 60)))
        g = GroundHeight(self.d)
        self.assertIsNone(g.ground(27 + 1 - 55.5 / 120, 71 + 55.5 / 120))
        self.assertEqual(g.height_above_ground(27 + 1 - 55.5 / 120, 71 + 55.5 / 120, 400.0, 191.0), 400.0)   # hole: metadata height kept

    def test_build_mosaic_across_seam_and_coverage(self):
        src = self.d / "src"
        src.mkdir()
        write_tile(src / "a.tif", 27, 71)
        write_tile(src / "b.tif", 27, 72)
        rep = DM.build(src, (71.9, 27.4, 72.1, 27.6), self.d / "out", margin_m=5000.0, log=lambda m: None)
        self.assertEqual(rep["coverage_map"], 1.0)
        g = GroundHeight(self.d / "out")
        for lo in (71.95, 71.9999, 72.0001, 72.05):
            self.assertAlmostEqual(g.ground(27.5, lo), plane(27.5, lo), delta=0.05)
        self.assertTrue((self.d / "out" / "dem.json").exists())
        rep2 = DM.build(src, (72.9, 27.4, 73.1, 27.6), self.d / "out2", margin_m=0.0, log=lambda m: None)    # half the map has no tile
        self.assertLess(rep2["coverage_map"], 0.6)
        self.assertIsNone(GroundHeight(self.d / "out2").ground(27.5, 73.05))

    def test_build_refuses_unrelated_tiles(self):
        src = self.d / "src"
        src.mkdir()
        write_tile(src / "a.tif", 10, 10)
        with self.assertRaises(ValueError):
            DM.build(src, (71.9, 27.4, 72.1, 27.6), self.d / "out", margin_m=0.0, log=lambda m: None)

    def test_resolve_order(self):
        pre = self.d / "pre"
        (pre / "dem").mkdir(parents=True)
        self.assertIsNone(DM.resolve("/no/such/dir", pre))
        write_tile(pre / "dem" / "dem.tif", 27, 71)
        self.assertEqual(DM.resolve("/no/such/dir", pre), pre / "dem")             # a cluster path from another machine falls back
        mine = self.d / "mine"
        mine.mkdir()
        write_tile(mine / "x.tif", 27, 71)
        self.assertEqual(DM.resolve(str(mine), pre), mine)

    def test_geoid(self):
        import rasterio
        from rasterio.transform import from_origin
        n = np.linspace(-90, 90, 721)[::-1]          # a synthetic 15' grid (rows 90 .. -90), N = latitude / 2 (lon-independent)
        a = np.repeat((n / 2.0)[:, None], 1441, 1).astype(np.float32)
        with rasterio.open(self.d / "g.tif", "w", driver="GTiff", width=1441, height=len(n), count=1, dtype="float32", crs="EPSG:4326",
                           transform=from_origin(-180.125, 90.125, 0.25, 0.25)) as o:
            o.write(a, 1)
        g = DM.Geoid(self.d / "g.tif")
        self.assertAlmostEqual(g.N(34.3, -118.6), 17.15, delta=1e-6)
        self.assertAlmostEqual(g.N(-12.4, 179.99), -6.2, delta=1e-6)

    def test_gate_height(self):
        g = DM.gate_height
        self.assertEqual(g(104.0, 100.0, 0.10), 100.0)      # +3.9 %: too small to matter, keep the metadata height
        self.assertEqual(g(96.0, 100.0, 0.10), 100.0)
        self.assertEqual(g(112.0, 100.0, 0.10), 112.0)      # +11.3 %: keep the correction
        self.assertEqual(g(80.0, 100.0, 0.10), 80.0)
        self.assertEqual(g(104.0, 100.0, 0), 104.0)         # gate off
        self.assertEqual(g(104.0, 100.0, None), 104.0)
        self.assertEqual(g(104.0, 0.0, 0.10), 104.0)        # no usable reference: no gate
        self.assertEqual(g(0.0, 100.0, 0.10), 0.0)

    def test_choose_takeoff_datum(self):
        ch = DM.choose_takeoff_datum
        # flat coastal terrain, range [0, 40]: an ellipsoidal 0 m arrives as -69 -> impossible as a surface height, its twin 0 m fits
        self.assertEqual(ch(-69.0, -69.0, (0.0, 40.0), 30.0)[0], "ellipsoid")
        self.assertEqual(ch(-69.0, -69.0, (0.0, 40.0), 30.0)[1], 0.0)
        # the same point given orthometrically: 0 m fits, the twin +69 m does not
        self.assertEqual(ch(0.0, -69.0, (0.0, 40.0), 30.0)[0], "orthometric")
        # rugged terrain [100, 900]: both readings fit -> the organiser convention stands
        d, h, info = ch(384.0, -34.5, (100.0, 900.0), 30.0)
        self.assertEqual((d, h), ("orthometric", 384.0))
        self.assertTrue(info["orthometric_ok"] and info["ellipsoid_ok"])
        # neither fits (take-off far above the prior area): still orthometric, flagged, DEM stays on
        d, h, info = ch(2000.0, -34.5, (100.0, 400.0), 30.0)
        self.assertEqual(d, "orthometric")
        self.assertEqual(info["choice"], "orthometric_implausible")
        # no geoid: nothing to test, no crash
        d, h, info = ch(300.0, None, (100.0, 400.0), 30.0)
        self.assertEqual((d, h, info["ellipsoid_ok"]), ("orthometric", 300.0, False))

    def test_preprocess_dem_stage(self):
        from nadirx import preprocess as PP
        write_utm_map(self.d / "map.tif", 27.5, 71.5)
        b = DM.map_bounds_ll(self.d / "map.tif", 0.0)
        self.assertTrue(71.45 < b[0] < 71.5 < b[2] < 71.55 and 27.45 < b[1] < 27.5 < b[3] < 27.55, b)
        out = self.d / "pre"
        out.mkdir()
        logs = []
        self.assertIsNone(PP.dem_stage(self.d / "map.tif", out, dict(dem_src=str(self.d / "none")), logs.append))
        self.assertTrue(any("ERROR" in line and "DEM OFF" in line for line in logs))
        with self.assertRaisesRegex(FileNotFoundError, "DEM source tiles missing"):
            PP.dem_stage(self.d / "map.tif", out, {"require_dem": True}, lambda m: None)
        src = self.d / "tiles"
        src.mkdir()
        write_tile(src / "a.tif", 27, 71)
        rep = PP.dem_stage(self.d / "map.tif", out, dict(dem_src=str(src), dem_margin_m=2000.0), lambda m: None)
        self.assertEqual(rep["coverage_map"], 1.0)
        self.assertTrue((out / "dem" / "dem.tif.done").exists())
        self.assertAlmostEqual(GroundHeight(out / "dem").ground(27.5, 71.5), plane(27.5, 71.5), delta=0.05)
        self.assertEqual(json.load(open(out / "dem" / "dem.json"))["sha256"], DM.sha256(out / "dem" / "dem.tif"))
        write_tile(src / "a.tif", 27, 71, hole=(slice(None), slice(None)))
        invalid = self.d / "invalid"
        with self.assertRaisesRegex(ValueError, "no usable coverage"):
            PP.dem_stage(self.d / "map.tif", invalid, {"dem_src": str(src), "require_dem": True}, lambda m: None)
        self.assertFalse((invalid / "dem" / "dem.tif.done").exists())
        self.assertIsNone(PP.dem_stage(self.d / "map.tif", invalid, {"dem_src": str(src)}, logs.append))
        self.assertIn("DEM OFF", logs[-1])
        write_tile(src / "a.tif", 10, 10)
        self.assertIsNone(PP.dem_stage(self.d / "map.tif", invalid, {"dem_src": str(src)}, logs.append))
        self.assertIn("overlaps the map", logs[-1])

    def test_candidate_loads_preprocessed_dem(self):
        from nadirx import coarse, config, fine, pipeline, preprocess
        from nadir import ir_engine
        import match_minima

        cfg = config.load(ENG / "tools/param/arms/endterm_ours_no_abstention.json")
        pre = self.d / "pre"
        ref = pre / "fine" / "reference_map" / "contest" / "ref.tif"
        ref.parent.mkdir(parents=True)
        write_utm_map(ref, 27.5, 71.5)
        cfg.update(preprocess=str(pre), map=str(ref), stock_matcher=True)
        logs = []
        with patch.dict(os.environ), patch.object(config, "swap_base", return_value=None), \
             patch.object(coarse, "Coarse"), patch.object(ir_engine.thermal, "ThermalMap"), \
             patch.object(match_minima, "load_matcher"), patch.object(match_minima, "autocast_fp16"), \
             patch.object(match_minima, "minima_pairs"), patch.object(fine.FS, "install", return_value=[]), \
             patch.object(fine.tempfile, "mkdtemp", return_value=str(self.d / "scratch")):
            with self.assertRaisesRegex(FileNotFoundError, "DEM missing"):
                pipeline.Pipeline({**cfg, "require_dem": True}, dev="cpu", log=logs.append)

            def assert_dem_off():
                pipe = pipeline.Pipeline(dict(cfg), dev="cpu", log=logs.append)
                try:
                    self.assertIsNone(pipe.fine.dem)
                    self.assertTrue(any("ERROR" in line and "DEM OFF" in line for line in logs))
                finally:
                    pipe.fine.pool.shutdown()
                    logs.clear()

            assert_dem_off()

            tiles = self.d / "models" / "dem"
            tiles.mkdir(parents=True)
            write_tile(tiles / "source.tif", 27, 71, hole=(slice(None), slice(None)))
            self.assertIsNone(preprocess.dem_stage(ref, pre, {"dem_src": str(tiles)}, logs.append))
            logs.clear()
            assert_dem_off()
            write_tile(tiles / "source.tif", 27, 71)
            rep = preprocess.dem_stage(ref, pre, {"require_dem": True, "dem_src": str(tiles)}, logs.append)
            self.assertEqual(rep["coverage_map"], 1.0)
            pipe = pipeline.Pipeline(cfg, dev="cpu", log=logs.append)
            try:
                self.assertEqual(pipe.dem_dir, str(pre / "dem"))
                self.assertEqual(len(pipe.fine.dem.tiles), 1)
                self.assertAlmostEqual(pipe.fine.dem.ground(27.5, 71.5), plane(27.5, 71.5), delta=0.05)
                self.assertTrue(any("dem_height on: 1 DEM tile(s)" in line for line in logs))
                self.assertFalse(any("DEM OFF" in line for line in logs))
            finally:
                pipe.fine.pool.shutdown()


if __name__ == "__main__":
    unittest.main()
