"""Map preprocessing: raw map in /data/map -> preprocess/ (build plan section 3). Fully automatic, resumable (each step, each level / side and
each band of token rows leaves a done marker), logged to <out>/preprocess.log. One process (--stage all), or split over many GPUs: --stage prep
once, --stage build --shard i/n for every i at once, --stage finish once (tools/param/prep_split.sh).

Layout written:
  map.vrt                     all GeoTIFFs of the map behind one file (a single file is linked through the VRT too)
  coarse_lohi.json            Pan's map-wide 1-99 % stretch (T1 path 1), full precision; + a local stretch grid with cfg local_stretch
                              (tokens and CFOG only; the fine copy keeps its map-wide stretch)
  fine/reference_map/<name>/ref.tif (+ .json)   fine matching's one-band 0.5 m copy, fine's own stretch (1-99.5 %, x254 + 1); the sidecar
                              names the raw map so crops finer than 0.5 m read it directly (best-ship StretchedSatMap)
  cfog/pan_<g>.npy|json       CFOG copies, one per scale in coarse/rankers/cfog.py LADDER that the altitude range needs
  bank/<side>/                BoQ/MegaLoc descriptors of every window, int8 with one fp32 scale per descriptor (T4 arm B), step 0.25;
                              only when the pipeline reads it (not with no_desc)
  tokens/L<level>/            maplora token store per zoom level, maplora's own PCA
  tokens_stock/L<level>/      stock DINOv2 token store (the shipped one); its PCA: tokens_stock/pca.pt + pca_fit.json with pca_fit map_wide
                              (fitted on real ground across the whole map before any band), else fitted on the first batch of reads (old)
  dem/dem.tif (+ dem.json)    the declared DEM tiles (cfg dem_src, default <models>/dem) cut to the map + 20 km (nadirx/dem.py); skipped without tiles
  map_inputs.json             raw map inventory and stretch settings used to check resumed builds
  token_checkpoint.sha256     MapLoRA hash used to prevent mixing incompatible token bands
  manifest.json               total bytes, the settings it was built with, sha256 of the models and code files, and seconds per stage
                              (summed over every process that ran it, resumes included)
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
    """audit 5 Dec: a marker whose text starts with "skipped" (older builds wrote that for a bank side they left out) is not done, so it is rebuilt."""
    q = Path(str(p) + ".done")
    return q.exists() and not q.read_text()[:7].lower().startswith("skipped")


def _mark(p):
    Path(str(p) + ".done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


MAP_EXT = (".tif", ".tiff")


def map_files(map_dir):
    """Every GeoTIFF under map_dir, any case of the extension (.TIF too), sorted (the mosaic order: later files on top)."""
    fs = sorted(str(p) for p in Path(map_dir).rglob("*") if p.is_file() and p.suffix.lower() in MAP_EXT)
    assert fs, f"no GeoTIFF (.tif / .tiff, any case) under {map_dir}"
    return fs


def _map_files(map_input):
    return map_files(map_input) if os.path.isdir(map_input) else [os.fspath(map_input)]


def _write_text_atomic(path, text):
    pending = path.with_suffix(".tmp")
    pending.write_text(text)
    pending.replace(path)


def _check_map_inputs(files, out, cfg, log, *, prep):
    """Make sure resume markers belong to the current map and stretch."""
    stamp = out / "map_inputs.json"
    if not stamp.exists():
        if not prep:
            return
        # Historical stores lack the input metadata. Keep supporting them without
        # recording the current input as if it were verified against their outputs.
        if any((out / name).exists() for name in ("source.json", "map.vrt", "coarse_lohi.json", "warped")):
            log(f"WARNING {out}: map input metadata unavailable for legacy preprocessing output")
            return

    inputs = []
    for file in files:
        path = Path(file).resolve()
        stat = path.stat()
        inputs.append(dict(path=os.path.relpath(path, out.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    current = json.dumps(dict(files=inputs, local_stretch=cfg.get("local_stretch")), sort_keys=True)
    if stamp.exists():
        if stamp.read_text() != current:
            raise ValueError(f"map files or stretch changed since preprocessing began in {out}. Use a fresh output directory.")
        return
    _write_text_atomic(stamp, current)


def _maplora(models):
    """The MapLoRA checkpoint, or None when the config disables it (maplora "none", the submission configs): stock network only."""
    p = models.get("maplora")
    return None if str(p).lower() == "none" else p


def _check_token_checkpoint(out, models, *, prep):
    stamp = out / "token_checkpoint.sha256"
    checkpoint = _maplora(models)
    if stamp.exists():
        if not checkpoint or not Path(checkpoint).is_file() or stamp.read_text().strip() != _sha(checkpoint):
            raise ValueError(f"MapLoRA checkpoint changed or is missing for {out}. Use the original checkpoint or a fresh output directory.")
    elif prep and checkpoint and Path(checkpoint).is_file() and not (out / "tokens").exists():
        # Legacy token files may already have a different checkpoint. Avoid
        # certifying their provenance retroactively.
        _write_text_atomic(stamp, _sha(checkpoint) + "\n")


def to_zone(f, epsg, out, log):
    """A map file in another UTM zone, warped once (bilinear, its own resolution, nodata 0) into zone epsg as a tiled BigTIFF in out/warped/.
    Resumable. rasterio only (PARAM's env has no osgeo / gdalwarp)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    tag = hashlib.sha256(str(Path(f).resolve()).encode()).hexdigest()[:10]      # NRSC scenes are all BAND.tif, one folder each
    dst = out / "warped" / f"{Path(f).parent.name}_{Path(f).stem}_{tag}_to{epsg}.tif"
    if _done(dst):
        return str(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with rasterio.open(f, OVERVIEW_LEVEL="NONE") as s, WarpedVRT(s, crs=f"EPSG:{epsg}", resampling=Resampling.bilinear, nodata=0) as v:
        prof = dict(driver="GTiff", count=v.count, dtype=v.dtypes[0], width=v.width, height=v.height, crs=v.crs, transform=v.transform, nodata=0,
                    tiled=True, blockxsize=512, blockysize=512, compress="deflate", predictor=2, BIGTIFF="IF_SAFER")
        with rasterio.open(dst, "w", **prof) as d:
            for _, w in d.block_windows(1):
                d.write(v.read(window=w), window=w)
    _mark(dst)
    log(f"warped {f} (EPSG:{rasterio.open(f).crs.to_epsg()}) -> EPSG:{epsg}: {dst} ({time.time() - t:.0f} s)")
    return str(dst)


def mosaic_vrt(files, dst):
    """One VRT over the files (all in one CRS) on the first file's pixel size: a ComplexSource per file with NODATA 0, so a scene's empty margin
    never paints over its neighbour; later files on top where both are valid; fractional offsets allowed (scenes need not share a grid);
    paths relative to the VRT (the build folder can move with the map, e.g. PARAM -> Jetson with the same /data layout); the sources' own
    overviews are never used (OVERVIEW_LEVEL NONE), so pixels match a build from overview-free files. rasterio only."""
    import rasterio
    from xml.sax.saxutils import escape
    meta = []
    for f in files:
        with rasterio.open(f) as s:
            meta.append((f, s.bounds, abs(s.res[0]), s.width, s.height, s.count, s.dtypes[0], s.crs))
    res = meta[0][2]
    L, T = min(m[1].left for m in meta), max(m[1].top for m in meta)
    R, B = max(m[1].right for m in meta), min(m[1].bottom for m in meta)
    W, H = int(round((R - L) / res)), int(round((T - B) / res))
    dt = {"uint16": "UInt16", "uint8": "Byte", "int16": "Int16", "float32": "Float32"}[meta[0][6]]
    base = Path(dst).resolve().parent
    x = [f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}">', f"<SRS>{escape(meta[0][7].to_wkt())}</SRS>",
         f"<GeoTransform>{L!r}, {res!r}, 0, {T!r}, 0, {-res!r}</GeoTransform>"]
    for band in range(1, meta[0][5] + 1):
        x.append(f'<VRTRasterBand dataType="{dt}" band="{band}"><NoDataValue>0</NoDataValue>')
        for f, b, r, w, h, *_ in meta:
            rel = os.path.relpath(Path(f).resolve(), base)
            x.append(f'<ComplexSource resampling="average"><SourceFilename relativeToVRT="1">{escape(rel)}</SourceFilename>'
                     f'<OpenOptions><OOI key="OVERVIEW_LEVEL">NONE</OOI></OpenOptions><SourceBand>{band}</SourceBand>'
                     f'<SrcRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/>'
                     f'<DstRect xOff="{(b.left - L) / res!r}" yOff="{(T - b.top) / res!r}" xSize="{w * r / res!r}" ySize="{h * r / res!r}"/>'
                     f"<NODATA>0</NODATA></ComplexSource>")
        x.append("</VRTRasterBand>")
    x.append("</VRTDataset>")
    Path(dst).write_text("\n".join(x) + "\n")
    with rasterio.open(dst) as v:       # every file is in it: GDAL opens each source, a missing one fails here
        for f in files:
            assert os.path.relpath(Path(f).resolve(), base) in Path(dst).read_text(), f"{f} missing from {dst}"
        v.read(1, window=((0, 1), (0, 1)))


def single_source(files, out, log=print):
    """The map as one dataset: the file itself when there is one file in a UTM zone without overviews (as before, byte-identical builds);
    else out/map.vrt over every file, minority-zone files first warped to the most common zone (ties: the lower EPSG). Fails loudly on mixed
    band counts / data types or a non-UTM CRS instead of dropping files."""
    import rasterio
    from collections import Counter
    out = Path(out)
    info = []
    for f in files:
        with rasterio.open(f) as s:
            info.append(dict(f=f, epsg=s.crs.to_epsg() if s.crs else None, kind=(s.count, s.dtypes[0]), res=abs(s.res[0]), ovr=len(s.overviews(1)),
                             nodata=s.nodata))
        i = info[-1]
        log(f"map file {f}: EPSG:{i['epsg']}, {i['kind'][0]} band(s) {i['kind'][1]}, {i['res']:g} m, nodata {i['nodata']}, overviews {i['ovr']}")
    utm = lambda e: e and (32601 <= e <= 32660 or 32701 <= e <= 32760)
    assert all(utm(i["epsg"]) for i in info), f"a map file is not in a UTM zone: {[(i['f'], i['epsg']) for i in info if not utm(i['epsg'])]}"
    kinds = Counter(i["kind"] for i in info)
    assert len(kinds) == 1, f"map files differ in band count / data type: {dict(kinds)}"
    zones = Counter(i["epsg"] for i in info)
    main = min(zones, key=lambda e: (-zones[e], e))
    if len(files) == 1 and not info[0]["ovr"]:
        return files[0]
    if len(zones) > 1:
        log(f"map files in {len(zones)} UTM zones {dict(zones)}: the others are warped to EPSG:{main}")
    srcs = [i["f"] if i["epsg"] == main else to_zone(i["f"], main, out, log) for i in info]
    vrt = out / "map.vrt"
    mosaic_vrt(srcs, vrt)
    log(f"map.vrt over {len(srcs)} file(s)")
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
                    nodata=0, tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=2,
                    BIGTIFF="IF_SAFER")      # over 4 GB (a 100 km map) needs BigTIFF; small maps stay classic TIFF, byte-identical
        bi = [1] if s.count == 1 else band_indexes(s)     # audit-dec01: one band read on a single-band map (band_indexes repeats band 1 three times; the result is the same)
        with rasterio.open(dst, "w", **prof) as d:
            block_rows = max(1, min(block_rows, (8 << 20) // (len(bi) * W)))     # audit-dec01: bound the float working array on the largest maps
            for r0 in range(0, H, block_rows):
                n = min(block_rows, H - r0)
                a = s.read(bi, window=Window(0, r0 * k, W * k, n * k), out_shape=(len(bi), n, W), resampling=Resampling.average).astype(np.float32)
                valid = a.min(0) > 0
                u = np.clip((a[0] - lo) / max(hi - lo, 1e-6) * 254 + 1, 1, 255).astype(np.uint8) * valid
                d.write(u, 1, window=Window(0, r0, W, n))
    Path(str(dst) + ".json").write_text(json.dumps(dict(src=str(src), src_rel=os.path.relpath(Path(src).resolve(), Path(dst).resolve().parent), gsd=gsd,
                                                        lo=lo, hi=hi, width=W, height=H)))     # src_rel: found again when the folders move together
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
    t = time.time()
    done = _done(dst / DM.OUT_NAME)
    try:
        if not dsrc or not Path(dsrc).is_dir() or not any(Path(dsrc).glob("*.tif")):
            raise FileNotFoundError(f"DEM source tiles missing at {dsrc!r}")
        rep = (json.loads((dst / "dem.json").read_text()) if done else
               DM.build(dsrc, DM.map_bounds_ll(src, 0.0), dst, float(cfg.get("dem_margin_m", DM.MARGIN_M)), log))
        if not rep["coverage_map"]:
            raise DM.DemCoverageError(f"DEM has no usable coverage over the map: {dst}")
    except (FileNotFoundError, DM.DemCoverageError) as exc:
        if cfg.get("require_dem"):
            raise
        log(f"ERROR {exc}: DEM OFF, continuing preprocessing")
        return None
    if done:
        return rep
    g = Path(dsrc) / "geoid" / DM.GEOID_NAME
    if g.exists():      # only read with cfg takeoff_datum "ellipsoid"
        import shutil
        (dst / "geoid").mkdir(exist_ok=True)
        shutil.copyfile(g, dst / "geoid" / DM.GEOID_NAME)
    _mark(dst / DM.OUT_NAME)
    log(f"dem done ({time.time() - t:.0f} s)")
    return rep


def prep(map_dir, out, cfg, log):
    """Stage 1, one process: the single map source, the offline DEM cut (dem_stage) and the coarse stretch, which every build unit reads.
    -> (src, epsg)."""
    files = _map_files(map_dir)
    _check_map_inputs(files, out, cfg, log, prep=True)
    src = single_source(files, out, log)
    log(f"map: {len(files)} file(s) -> {src}")
    import rasterio
    with rasterio.open(src) as s:
        epsg, res = s.crs.to_epsg(), abs(s.res[0])
    log(f"map CRS EPSG:{epsg}, {res:g} m per pixel")
    assert epsg and (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760), f"map CRS EPSG:{epsg} is not a UTM zone; the readers assume UTM"
    dem_stage(src, out, cfg, log)      # offline: DEM tiles shipped in models/dem (tools/dem_fetch.py) cut to this map; skipped if absent
    from coarse.map_reader import Pan
    lohi = out / "coarse_lohi.json"
    if not lohi.exists():
        t = time.time()
        p = Pan(src, "pan", (1, 2, 3), None, local=cfg.get("local_stretch"))      # local_stretch: map_reader.local_grid settings; off by default
        _write_text_atomic(lohi, json.dumps(dict(lo=float(p.lo), hi=float(p.hi), **({"local": p.local} if p.local else {}))))
        log(f"coarse stretch lo {float(p.lo)!r} hi {float(p.hi)!r}{' + local ' + str(cfg['local_stretch']) if p.local else ''} ({time.time() - t:.0f} s)")
    if cfg.get("fine_ref") and not (out / "fine").exists():
        os.symlink(cfg["fine_ref"], out / "fine")       # eval maps: reuse the existing fine working copy (reference_map/<name>/ref.tif)
        log(f"fine -> {cfg['fine_ref']}")
    source = dict(src=src, src_rel=os.path.relpath(Path(src).resolve(), out.resolve()), epsg=epsg)
    _write_text_atomic(out / "source.json", json.dumps(source))
    return src, epsg


def variants_of(cfg):
    return cfg.get("tokens_variants") or ["maplora"]      # job A adds "stock": stock DINOv2 tokens with their own fitted PCA


def units(out, src, cfg):
    """Every build unit, in a fixed order: the fine copy, one per CFOG scale, one per bank side (only when the pipeline reads the bank:
    cfg "bank", off with no_desc), one per band of CHUNK token rows per level. A shard i of n builds units[i::n]."""
    from coarse.rankers import dino_tokens as PL
    from nadirx.coarse import MapPan
    levels, sides, scales = needed(cfg)
    u = [] if cfg.get("fine_ref") else [("fine",)]
    u += [("cfog", g) for g in scales]
    u += [("bank", side) for side in sides] if cfg.get("bank", True) else []
    lh = json.load(open(out / "coarse_lohi.json"))
    sc = MapPan(src, lh["lo"], lh["hi"], lh.get("local"))
    for var in variants_of(cfg):
        for lev in levels:
            u += [("tok", var, lev, b) for b in range(PL.Store.n_bands(sc, PL.Dino, lev))]     # grid sizes need only the class's cell size
    return u, sc


def build(out, src, models, cfg, log, shard=(0, 1), dev="cuda"):
    """Stage 2: shard i of n builds its units. Shards share nothing but the disk, so they can run at once on any GPUs or machines."""
    import torch
    i, n = shard
    torch.manual_seed(42)
    np.random.seed(42)
    allu, sc = units(out, src, cfg)
    mine = allu[i::n]
    log(f"shard {i}/{n}: {len(mine)} of {len(allu)} units")
    name = cfg.get("map_name", "contest")
    if ("fine",) in mine:
        fdir = out / "fine" / "reference_map" / name
        fdir.mkdir(parents=True, exist_ok=True)
        fref = fdir / "ref.tif"
        if not _done(fref):
            t = time.time()
            if sc.res > 0.5 + 1e-6:
                log(f"note: the map ({sc.res:g} m) is coarser than the 0.5 m copy; it is upsampled")
            r = fine_copy(src, fref)
            _mark(fref)
            log(f"fine copy 0.5 m: lo {r['lo']!r} hi {r['hi']!r} ({time.time() - t:.0f} s)")
    from coarse.rankers import cfog as CF, descriptors as DS, dino_tokens as PL
    from nadirx.coarse import quantize_bank
    for g in [x[1] for x in mine if x[0] == "cfog"]:
        d = out / "cfog"
        if not _done(d / f"pan_{g:g}"):
            t = time.time()
            CF.Cfog.write(d, sc, g, log)
            _mark(d / f"pan_{g:g}")
            log(f"CFOG {g:g} m done ({time.time() - t:.0f} s)")
    sides = [x[1] for x in mine if x[0] == "bank" and not _done(out / "bank" / str(x[1]))]
    toks = [x for x in mine if x[0] == "tok" and not _done(out / ("tokens" if x[1] == "maplora" else "tokens_stock") / f"L{x[2]}")]
    if not sides and not toks:
        return
    workers = int(cfg.get("workers", 4))
    ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], dev, lora=_maplora(models))
    if sides:
        heads = DS.Heads(ext, models["heads_dir"], dev)
        desc = DS.Descriptors(ext, heads, dev)       # the map side is stock BoQ / MegaLoc
        for side in sides:
            d = out / "bank" / str(side)
            t = time.time()
            desc.write(d, sc, side, workers, log)
            quantize_bank(d)
            _mark(d)
            log(f"bank {side} m done ({time.time() - t:.0f} s)")
        del desc, heads
    for var in variants_of(cfg):
        ext_v, sub, pcas = token_setup(out, ext, var, dev)
        for lev in sorted({x[2] for x in toks if x[1] == var}):
            d = out / sub / f"L{lev}"
            t = time.time()
            if n == 1:      # the whole level here: Store.write finishes it (the stock variant fits its PCA on the first batch, so only here)
                PL.Store.write(d, sc, ext_v, lev, pcas, workers, log, PL.DEFAULTS["facet"])
                _mark(d)
            else:
                PL.Store.write(d, sc, ext_v, lev, pcas, workers, log, PL.DEFAULTS["facet"], bands=[x[3] for x in toks if x[1:3] == (var, lev)])
            log(f"{sub} L{lev} shard {i}/{n} done ({time.time() - t:.0f} s)")
            if dev == "cuda":
                torch.cuda.empty_cache()



def pca_mode(cfg):
    m = cfg.get("pca_fit", "first_batch")
    assert m in ("first_batch", "map_wide"), f"pca_fit {m!r}: first_batch | map_wide"
    return m


def check_pca_mode(out, cfg):
    """A stock store keeps the PCA mode it was started with: mixing modes in one store would mix two PCA spaces."""
    root = Path(out) / "tokens_stock"
    if "stock" not in variants_of(cfg) or not root.exists():
        return
    built = json.load(open(root / "pca_fit.json"))["mode"] if (root / "pca_fit.json").exists() else (
        "first_batch" if any(root.glob("L*/band_*.done")) or any(root.glob("L*/pca.pt")) else None)
    assert built in (None, pca_mode(cfg)), f"{root} was built with pca_fit {built}; this run asks for {pca_mode(cfg)}: use a new --out"


def fit_stock_pca(out, src, cfg, log, dev):
    """pca_fit map_wide: fit the stock PCA once, on real ground across the whole map at the lowest level the build needs, and save it with its
    record before any band is built. Shards and finish load it from there (this is what lets the stock store be split over GPUs)."""
    from coarse.rankers import dino_tokens as PL
    from nadirx.coarse import MapPan
    root = Path(out) / "tokens_stock"
    if pca_mode(cfg) != "map_wide" or "stock" not in variants_of(cfg) or (root / "pca.pt").exists():
        return
    import torch
    root.mkdir(parents=True, exist_ok=True)
    lh = json.load(open(Path(out) / "coarse_lohi.json"))
    sc = MapPan(src, lh["lo"], lh["hi"], lh.get("local"))
    lev = min(needed(cfg)[0])
    ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], dev)
    t = time.time()
    mpp = PL.mpp_of(lev)
    pca, info = PL.fit_map_pca(sc, ext, mpp, PL.DEFAULTS["dims"], PL.DEFAULTS["facet"], int(cfg.get("workers", 4)), log=log)
    info.update(level=lev, first_batch_real_share=PL.first_batch_share(sc, ext, mpp), seconds=time.time() - t)
    PL.save_pca(root / "pca.pt.tmp", pca)
    os.replace(root / "pca.pt.tmp", root / "pca.pt")
    _write_text_atomic(root / "pca_fit.json", json.dumps(info, indent=1))
    log(f"stock PCA (map_wide) saved: {info}")
    del ext
    if dev == "cuda":
        torch.cuda.empty_cache()


def token_setup(out, ext, var, dev):
    from coarse.rankers import dino_tokens as PL
    if var == "stock":
        ext_v, sub = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], dev), "tokens_stock"
        root = out / sub
        if (root / "pca.pt").exists():      # pca_fit map_wide: fitted on the whole map in prep, before any band
            return ext_v, sub, {PL.DEFAULTS["facet"]: PL.Store.load_pca(root, dev)}
        # first_batch: one PCA for every level, fitted on the first batch of the first level built and saved with its first band (so a resume
        # reloads it). Lowest level first by number (sorted() on names put L10 before L2; harmless only while every level holds the same PCA).
        made = sorted(root.glob("L*/pca.pt"), key=lambda q: int(q.parent.name[1:]))
        pcas = {PL.DEFAULTS["facet"]: PL.Store.load_pca(made[0].parent, dev)} if made else {}
        return ext_v, sub, pcas
    assert ext.fixed_pca is not None, "maplora checkpoint has no PCA"
    return ext, "tokens", {PL.DEFAULTS["facet"]: ext.fixed_pca}


def finish(out, src, epsg, models, cfg, log, t_all, dev="cuda"):
    """Stage 3, one process, after every shard: each token level's meta.json, then the manifest. Fails if a unit is missing."""
    from coarse.rankers import dino_tokens as PL
    t_fin = time.time()
    allu, sc = units(out, src, cfg)
    for x in allu:
        p = {"fine": lambda: out / "fine" / "reference_map" / cfg.get("map_name", "contest") / "ref.tif",
             "cfog": lambda: out / "cfog" / f"pan_{x[1]:g}", "bank": lambda: out / "bank" / str(x[1])}.get(x[0])
        assert p is None or _done(p()), f"unit {x} not built"
    levels, sides, scales = needed(cfg)
    ext = None
    for var in variants_of(cfg):
        sub = "tokens" if var == "maplora" else "tokens_stock"
        for lev in levels:
            d = out / sub / f"L{lev}"
            if not _done(d):
                if ext is None:     # only for the checkpoint's PCA: the CPU is enough, so finish needs no GPU
                    ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], "cpu", lora=_maplora(models))
                ext_v, _, pcas = token_setup(out, ext, var, "cpu")
                PL.Store.finish(d, sc, ext_v, lev, pcas, log, PL.DEFAULTS["facet"])
                _mark(d)
    _stage_seconds(out, "finish", time.time() - t_fin)
    dj = out / "dem" / "dem.json"
    man = dict(built=time.strftime("%Y-%m-%d %H:%M:%S %z"), source=src, source_rel=os.path.relpath(Path(src).resolve(), out.resolve()), epsg=epsg, levels=levels, sides=sides if cfg.get("bank", True) else [],
               cfog_scales=scales, cfg=cfg, dem=json.load(open(dj)) if dj.exists() else None,
               models={k: _sha(v) for k, v in models.items() if os.path.isfile(v)}, seconds=time.time() - t_all,
               stage_seconds=json.load(open(out / "stage_seconds.json")) if (out / "stage_seconds.json").exists() else None,
               pca_fit=json.load(open(out / "tokens_stock" / "pca_fit.json")) if (out / "tokens_stock" / "pca_fit.json").exists() else None,
               code={f: _sha(ROOT / f) for f in CODE_FILES},     # the files that decide the outputs (PARAM copies carry no git)
               bytes=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()))
    json.dump(man, open(out / "manifest.json", "w"), indent=1)
    log(f"preprocess done: {man['bytes'] / 1e9:.2f} GB; this process {man['seconds'] / 3600:.2f} h; stages (all processes) {man['stage_seconds']}")
    return man


def run(map_dir, out, models, cfg=None, dev="cuda", stage="all", shard=(0, 1)):
    """map_dir: the organisers' map folder; out: preprocess/; models: dict of weight paths (nadirx/config.py).
    stage all = prep, build (one shard) and finish in this process, as before. A split build: prep once, then build with shard i/n for
    i = 0..n-1 (any machines that share the disk), then finish once."""
    cfg = cfg or {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = _log(out)
    t_all = time.time()
    _check_token_checkpoint(out, models, prep=stage in ("all", "prep"))
    check_pca_mode(out, cfg)
    if stage in ("all", "prep"):
        src, epsg = prep(map_dir, out, cfg, log)
        levels, sides, scales = needed(cfg)
        log(f"to build: token levels {levels}, bank sides {sides if cfg.get('bank', True) else 'none (bank off)'}, CFOG scales {scales}; "
            f"{len(units(out, src, cfg)[0])} units; stock PCA {pca_mode(cfg) if 'stock' in variants_of(cfg) else '-'}")
        fit_stock_pca(out, src, cfg, log, dev)
    else:
        sj = json.load(open(out / "source.json"))
        src, epsg = sj["src"], sj["epsg"]
        if (out / "map_inputs.json").exists():
            _check_map_inputs(_map_files(map_dir), out, cfg, log, prep=False)
    _stage_seconds(out, "prep" if stage in ("all", "prep") else None, time.time() - t_all)
    if stage == "prep":
        return None
    if stage in ("all", "build"):
        t = time.time()
        build(out, src, models, cfg, log, shard if stage == "build" else (0, 1), dev)
        _stage_seconds(out, "build" if stage == "all" else f"build_{shard[0]}_{shard[1]}", time.time() - t)
    if stage in ("all", "finish"):
        return finish(out, src, epsg, models, cfg, log, t_all, dev)


def _stage_seconds(out, name, sec):
    """audit 5 Dec: seconds per stage, summed over every process that ran it (resumes, shards), in stage_seconds.json; the manifest copies it.
    The manifest's old 'seconds' counted only the last process (a resumed d1 build said 0.28 h for about 1.29 h)."""
    if name is None:
        return
    p = Path(out) / "stage_seconds.json"
    d = json.load(open(p)) if p.exists() else {}
    d[name] = d.get(name, 0.0) + sec
    _write_text_atomic(p, json.dumps(d, indent=1))


CODE_FILES = ("nadirx/preprocess.py", "coarse/map_reader.py", "coarse/rankers/dino_tokens.py", "coarse/rankers/cfog.py", "coarse/common.py",
              "nadirx/coarse.py", "fine_bs/nadir/d1.py")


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
    ap.add_argument("--stage", default="all", choices=("all", "prep", "build", "finish"),
                    help="all, or a split build: prep (map, offline DEM, stretch), then build x n at once, then finish")
    ap.add_argument("--shard", default="0/1", help="i/n with --stage build: this process builds units i, i + n, i + 2n, ...")
    ap.add_argument("--bank", choices=("auto", "on", "off"), default="auto", help="BoQ / MegaLoc bank; auto = off when the config sets no_desc")
    ap.add_argument("--pca-fit", choices=("first_batch", "map_wide"), default=None,
                    help="stock-token PCA: map_wide fits it on real ground across the whole map (audit 5 Dec); default: the config's, else first_batch")
    a = ap.parse_args()
    c = C.load(a.config)
    pc = dict(c.get("preprocess_cfg", {}))
    pc.setdefault("dem_src", str(Path(c["models"]) / "dem"))      # declared DEM tiles ship inside models/ (tools/dem_fetch.py)
    if c.get("require_dem"):
        pc["require_dem"] = True
    if a.tokens_variants:
        pc["tokens_variants"] = a.tokens_variants.split(",")
    pc["bank"] = (not c.get("no_desc", False)) if a.bank == "auto" else a.bank == "on"
    if a.pca_fit:
        pc["pca_fit"] = a.pca_fit
    i, n = map(int, a.shard.split("/"))
    assert 0 <= i < n
    if a.dem_only:
        o = Path(a.out)
        man_p = o / "manifest.json"
        src_ = json.load(open(man_p))["source"] if man_p.exists() else single_source(_map_files(a.map), o)
        rep_ = dem_stage(Path(src_), o, pc, _log(o))
        if rep_ is not None and man_p.exists():
            m_ = json.load(open(man_p))
            m_["dem"] = rep_
            json.dump(m_, open(man_p, "w"), indent=1)
    else:
        run(a.map, a.out, C.models(c), pc, stage=a.stage, shard=(i, n))
