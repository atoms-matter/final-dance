"""Map preprocessing: raw map in /data/map -> preprocess/ (build plan section 3). Fully automatic, resumable (each step and each level / side
leaves a done marker), logged to <out>/preprocess.log.

Layout written:
  map.vrt                     all GeoTIFFs of the map behind one file (a single file is linked through the VRT too)
  coarse_lohi.json            Pan's map-wide 1-99 % stretch (T1 path 1), full precision
  fine/reference_map/<name>/ref.tif (+ .json)   fine matching's one-band 0.5 m copy, fine's own stretch (1-99.5 %, x254 + 1); the sidecar
                              names the raw map so crops finer than 0.5 m read it directly (best-ship StretchedSatMap)
  cfog/pan_<g>.npy|json       CFOG copies, one per scale in coarse/rankers/cfog.py LADDER that the altitude range needs
  bank/<side>/                BoQ/MegaLoc descriptors of every window, int8 with one fp32 scale per descriptor (T4 arm B), step 0.25
  tokens/L<level>/            maplora token store per zoom level, maplora's own PCA
  dem/dem.tif (+ dem.json)    the declared DEM tiles (cfg dem_src, default <models>/dem) cut to the map + 20 km (nadirx/dem.py); skipped without tiles
  manifest.json               every file with its size and sha256 of the small ones, and the settings it was built with
"""
import glob
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "fine_bs"), str(ROOT / "fine_bs" / "scripts")]


def _log(out):
    f = open(Path(out) / "preprocess.log", "a")

    def log(m):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}"
        print(line, file=sys.stderr, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def _done(p):
    return Path(str(p) + ".done").exists()


def _mark(p):
    Path(str(p) + ".done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def map_files(map_dir):
    fs = sorted(glob.glob(os.path.join(map_dir, "**", "*.tif"), recursive=True) + glob.glob(os.path.join(map_dir, "**", "*.tiff"), recursive=True))
    assert fs, f"no GeoTIFF under {map_dir}"
    return fs


def build_vrt(files, dst):
    """One VRT over every map file (kilobytes). gdalbuildvrt semantics through rasterio's GDAL: later files win where they overlap."""
    from osgeo import gdal      # noqa: imported lazily, only for several files
    gdal.BuildVRT(str(dst), files)


def single_source(files, out):
    if len(files) == 1:
        return files[0]
    vrt = Path(out) / "map.vrt"
    if not vrt.exists():
        try:
            build_vrt(files, vrt)
        except ImportError:
            import subprocess
            subprocess.run(["gdalbuildvrt", str(vrt), *files], check=True)
    return str(vrt)


def fine_copy(src, dst, gsd=0.5, block_rows=512, limits=None):
    """best-ship nadir.d1.build_rgb_reference with one band instead of three identical ones (the crop reader turns both into the same grey).
    Same stretch (stretch_limits: 1-99.5 % of a 1/16 read, x254 + 1, 0 = nodata), deflate, 256 px tiles."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.windows import Window
    from nadir.d1 import band_indexes, stretch_limits
    lo, hi = limits or stretch_limits(src)
    with rasterio.open(src) as s:
        k = gsd / s.res[0]
        W, H = int(s.width / k), int(s.height / k)
        prof = dict(driver="GTiff", count=1, dtype="uint8", width=W, height=H, crs=s.crs, transform=Affine(gsd, 0, s.bounds.left, 0, -gsd, s.bounds.top),
                    nodata=0, tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=2)
        bi = band_indexes(s)
        with rasterio.open(dst, "w", **prof) as d:
            for r0 in range(0, H, block_rows):
                n = min(block_rows, H - r0)
                a = s.read(bi, window=Window(0, r0 * k, W * k, n * k), out_shape=(3, n, W), resampling=Resampling.average).astype(np.float32)
                valid = a.min(0) > 0
                u = np.clip((a[0] - lo) / (hi - lo) * 254 + 1, 1, 255).astype(np.uint8) * valid
                d.write(u, 1, window=Window(0, r0, W, n))
    Path(str(dst) + ".json").write_text(json.dumps(dict(src=str(src), gsd=gsd, lo=lo, hi=hi, width=W, height=H)))
    return dict(lo=lo, hi=hi)


def needed(cfg):
    """Levels, bank sides and CFOG scales the altitude and focal-length range can need (alt above take-off, metres; focal length, pixels)."""
    from coarse.common import level_of
    from coarse.rankers import cfog as CF
    from coarse.rankers.descriptors import SIDES
    a0, a1 = cfg.get("alt_range", (100.0, 3000.0))
    f0, f1 = cfg.get("fx_range", (150.0, 210.0))
    g0, g1 = a0 / f1, a1 / f0
    L0, L1 = level_of(g0), level_of(g1)
    levels = sorted(set(range(max(0, L0 - 1), L1 + 1)))       # -1: the finer reported level under finer_below_m
    cx = cfg.get("cx_px", 160.0)
    foot = lambda h, f: h * 2 * cx / f
    sides = sorted({min(SIDES, key=lambda s: abs(s - foot(h, f))) for h in np.geomspace(a0, a1, 64) for f in (f0, f1)})
    scales = sorted({g for gsd in np.geomspace(g0, g1, 64) for g in CF.band_of(gsd)})
    return levels, sides, scales


def dem_stage(src, out, cfg, log):
    """dem/dem.tif + dem.json (nadirx/dem.py build): the declared DEM tiles shipped in cfg dem_src (default <models>/dem) cut to this map.
    Offline: reads local files only. No dem_src folder -> skipped and logged (the pipeline then runs with the DEM features off)."""
    from nadirx import dem as DM
    dsrc = cfg.get("dem_src")
    dst = out / "dem"
    if not dsrc or not Path(dsrc).is_dir() or not any(Path(dsrc).glob("*.tif")):
        log(f"dem: no DEM tiles at {dsrc!r}: skipped (DEM features will be off)")
        return None
    if _done(dst / DM.OUT_NAME):
        return json.load(open(dst / "dem.json"))
    t = time.time()
    rep = DM.build(dsrc, DM.map_bounds_ll(src, 0.0), dst, float(cfg.get("dem_margin_m", DM.MARGIN_M)), log)
    g = Path(dsrc) / "geoid" / DM.GEOID_NAME
    if g.exists():      # only read with cfg takeoff_datum "ellipsoid"
        import shutil
        (dst / "geoid").mkdir(exist_ok=True)
        shutil.copyfile(g, dst / "geoid" / DM.GEOID_NAME)
    _mark(dst / DM.OUT_NAME)
    log(f"dem done ({time.time() - t:.0f} s)")
    return rep


def run(map_dir, out, models, cfg=None, dev="cuda"):
    """map_dir: the organisers' map folder; out: preprocess/; models: dict of weight paths (nadirx/config.py)."""
    import torch
    cfg = cfg or {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = _log(out)
    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    files = map_files(map_dir) if os.path.isdir(map_dir) else [map_dir]
    src = single_source(files, out)
    log(f"map: {len(files)} file(s) -> {src}")
    import rasterio
    with rasterio.open(src) as s:
        epsg, res = s.crs.to_epsg(), abs(s.res[0])
    log(f"map CRS EPSG:{epsg}, {res:g} m per pixel")
    assert epsg and (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760), f"map CRS EPSG:{epsg} is not a UTM zone; the readers assume UTM"
    dem_rep = dem_stage(src, out, cfg, log)
    from coarse.map_reader import Pan
    lohi = out / "coarse_lohi.json"
    if not lohi.exists():
        t = time.time()
        p = Pan(src, "pan", (1, 2, 3), None)
        json.dump(dict(lo=float(p.lo), hi=float(p.hi)), open(lohi, "w"))
        log(f"coarse stretch lo {float(p.lo)!r} hi {float(p.hi)!r} ({time.time() - t:.0f} s)")
    name = cfg.get("map_name", "contest")
    if cfg.get("fine_ref") and not (out / "fine").exists():
        os.symlink(cfg["fine_ref"], out / "fine")       # eval maps: reuse the existing fine working copy (reference_map/<name>/ref.tif)
        log(f"fine -> {cfg['fine_ref']}")
    fdir = out / "fine" / "reference_map" / name
    fdir.mkdir(parents=True, exist_ok=True)
    fref = fdir / "ref.tif"
    if not cfg.get("fine_ref") and not _done(fref):
        t = time.time()
        if res > 0.5 + 1e-6:
            log(f"note: the map ({res:g} m) is coarser than the 0.5 m copy; it is upsampled")
        r = fine_copy(src, fref)
        _mark(fref)
        log(f"fine copy 0.5 m: lo {r['lo']!r} hi {r['hi']!r} ({time.time() - t:.0f} s)")
    levels, sides, scales = needed(cfg)
    log(f"to build: token levels {levels}, bank sides {sides}, CFOG scales {scales}")
    from coarse.rankers import cfog as CF, descriptors as DS, dino_tokens as PL
    from nadirx.coarse import MapPan, quantize_bank
    lh = json.load(open(lohi))
    sc = MapPan(src, lh["lo"], lh["hi"])
    for g in scales:
        d = out / "cfog"
        if not _done(d / f"pan_{g:g}"):
            t = time.time()
            CF.Cfog.write(d, sc, g, log)
            _mark(d / f"pan_{g:g}")
            log(f"CFOG {g:g} m done ({time.time() - t:.0f} s)")
    ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], dev, lora=models["maplora"])
    heads = DS.Heads(ext, models["heads_dir"], dev)
    desc = DS.Descriptors(ext, heads, dev)       # the map side is stock BoQ / MegaLoc
    workers = int(cfg.get("workers", 4))
    for side in sides:
        d = out / "bank" / str(side)
        if not _done(d):
            t = time.time()
            desc.write(d, sc, side, workers, log)
            quantize_bank(d)
            _mark(d)
            log(f"bank {side} m done ({time.time() - t:.0f} s)")
    del desc, heads
    variants = cfg.get("tokens_variants") or ["maplora"]      # job A adds "stock": stock DINOv2 tokens with their own fitted PCA
    for var in variants:
        if var == "stock":
            ext_v, sub = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], dev), "tokens_stock"
            made = sorted((out / sub).glob("L*/pca.pt"))
            pcas = {PL.DEFAULTS["facet"]: PL.Store.load_pca(made[0].parent, dev)} if made else {}     # one PCA for every level, fitted on the first built
        else:
            assert ext.fixed_pca is not None, "maplora checkpoint has no PCA"
            ext_v, sub, pcas = ext, "tokens", {PL.DEFAULTS["facet"]: ext.fixed_pca}
        for lev in levels:
            d = out / sub / f"L{lev}"
            if not _done(d):
                t = time.time()
                PL.Store.write(d, sc, ext_v, lev, pcas, workers, log, PL.DEFAULTS["facet"])
                _mark(d)
                log(f"{sub} L{lev} done ({time.time() - t:.0f} s)")
            if dev == "cuda":
                torch.cuda.empty_cache()
    man = dict(built=time.strftime("%Y-%m-%d %H:%M:%S"), source=src, epsg=epsg, levels=levels, sides=sides, cfog_scales=scales, cfg=cfg, dem=dem_rep,
               models={k: _sha(v) for k, v in models.items() if os.path.isfile(v)}, seconds=time.time() - t_all,
               bytes=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()))
    json.dump(man, open(out / "manifest.json", "w"), indent=1)
    log(f"preprocess done: {man['bytes'] / 1e9:.2f} GB in {man['seconds'] / 3600:.2f} h")
    return man


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    import argparse
    from nadirx import config as C
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="/data/map")
    ap.add_argument("--out", default="/data/preprocess")
    ap.add_argument("--config", default=None)
    ap.add_argument("--tokens-variants", default=None, help="comma list: maplora (default), stock (job A's stock-token store)")
    ap.add_argument("--dem-only", action="store_true", help="only the dem/ step, into an existing preprocess folder (its manifest names the map)")
    a = ap.parse_args()
    c = C.load(a.config)
    pc = dict(c.get("preprocess_cfg", {}))
    pc.setdefault("dem_src", str(Path(c["models"]) / "dem"))      # declared DEM tiles ship inside models/ (tools/dem_fetch.py)
    if a.tokens_variants:
        pc["tokens_variants"] = a.tokens_variants.split(",")
    if a.dem_only:
        o = Path(a.out)
        man_p = o / "manifest.json"
        src_ = json.load(open(man_p))["source"] if man_p.exists() else single_source(map_files(a.map) if os.path.isdir(a.map) else [a.map], o)
        rep_ = dem_stage(Path(src_), o, pc, _log(o))
        if rep_ is not None and man_p.exists():
            m_ = json.load(open(man_p))
            m_["dem"] = rep_
            json.dump(m_, open(man_p, "w"), indent=1)
    else:
        run(a.map, a.out, C.models(c), pc)
