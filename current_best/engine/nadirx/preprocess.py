import hashlib
import json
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


MAP_EXT = (".tif", ".tiff")


def map_files(map_dir):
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
    stamp = out / "map_inputs.json"
    if not stamp.exists():
        if not prep:
            return
        if any((out / name).exists() for name in ("source.json", "map.vrt", "coarse_lohi.json", "warped")):
            log(f"WARNING {out}: map input metadata unavailable for legacy preprocessing output")
            return

    inputs = []
    for file in files:
        path = Path(file).resolve()
        stat = path.stat()
        inputs.append(dict(path=os.path.relpath(path, out.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    current = json.dumps(dict(files=inputs, local_stretch=None), sort_keys=True)
    if stamp.exists():
        if stamp.read_text() != current:
            raise ValueError(f"map files or stretch changed since preprocessing began in {out}. Use a fresh output directory.")
        return
    _write_text_atomic(stamp, current)


def to_zone(f, epsg, out, log):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    tag = hashlib.sha256(str(Path(f).resolve()).encode()).hexdigest()[:10]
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
    with rasterio.open(dst) as v:
        for f in files:
            assert os.path.relpath(Path(f).resolve(), base) in Path(dst).read_text(), f"{f} missing from {dst}"
        v.read(1, window=((0, 1), (0, 1)))


def single_source(files, out, log=print):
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
    kinds = Counter(i["kind"] for i in info)
    assert len(kinds) == 1, f"map files differ in band count / data type: {dict(kinds)}"
    zones = Counter(i["epsg"] for i in info if utm(i["epsg"]))
    if zones:
        main = min(zones, key=lambda e: (-zones[e], e))
    else:
        # audit 5 Dec: no file is in a UTM zone (this used to stop the run): warp everything to the UTM zone of the map's centre
        assert all(i["epsg"] for i in info), f"a map file has no CRS: {[i['f'] for i in info if not i['epsg']]}"
        main = utm_of(files)
    bad = [i for i in info if not utm(i["epsg"])]
    if bad:
        log(f"map files not in a UTM zone {[(i['f'], i['epsg']) for i in bad]}: warped to EPSG:{main}")
    if len(files) == 1 and not info[0]["ovr"] and not bad:
        return files[0]
    if len(zones) > 1:
        log(f"map files in {len(zones)} UTM zones {dict(zones)}: the others are warped to EPSG:{main}")
    srcs = [i["f"] if i["epsg"] == main else to_zone(i["f"], main, out, log) for i in info]
    vrt = out / "map.vrt"
    mosaic_vrt(srcs, vrt)
    log(f"map.vrt over {len(srcs)} file(s)")
    return str(vrt)


def utm_of(files):
    """EPSG code of the UTM zone holding the centre of the files' combined bounds (WGS84 zones 326xx north, 327xx south)."""
    import rasterio
    from rasterio.warp import transform_bounds
    bs = []
    for f in files:
        with rasterio.open(f) as s:
            bs.append(transform_bounds(s.crs, "EPSG:4326", *s.bounds))
    lon = (min(b[0] for b in bs) + max(b[2] for b in bs)) / 2
    lat = (min(b[1] for b in bs) + max(b[3] for b in bs)) / 2
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) % 60 + 1


def fine_copy(src, dst, gsd=0.5, block_rows=512, limits=None):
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
                    BIGTIFF="IF_SAFER")
        bi = [1] if s.count == 1 else band_indexes(s)
        with rasterio.open(dst, "w", **prof) as d:
            block_rows = max(1, min(block_rows, (8 << 20) // (len(bi) * W)))
            for r0 in range(0, H, block_rows):
                n = min(block_rows, H - r0)
                a = s.read(bi, window=Window(0, r0 * k, W * k, n * k), out_shape=(len(bi), n, W), resampling=Resampling.average).astype(np.float32)
                valid = a.min(0) > 0
                u = np.clip((a[0] - lo) / max(hi - lo, 1e-6) * 254 + 1, 1, 255).astype(np.uint8) * valid
                d.write(u, 1, window=Window(0, r0, W, n))
    Path(str(dst) + ".json").write_text(json.dumps(dict(src=str(src), src_rel=os.path.relpath(Path(src).resolve(), Path(dst).resolve().parent), gsd=gsd,
                                                        lo=lo, hi=hi, width=W, height=H)))
    return dict(lo=lo, hi=hi)


def needed(cfg):
    from coarse.common import level_of
    from coarse.rankers import cfog as CF
    from coarse.rankers.descriptors import SIDES
    a0, a1 = cfg.get("alt_range", (100.0, 3000.0))
    f0, f1 = cfg.get("fx_range", (150.0, 210.0))
    g0, g1 = a0 / f1, a1 / f0
    L0, L1 = level_of(g0), level_of(g1)
    levels = sorted(set(range(max(0, L0 - 1), L1 + 1)))
    cx = cfg.get("cx_px", 160.0)
    foot = lambda h, f: h * 2 * cx / f
    sides = sorted({min(SIDES, key=lambda s: abs(s - foot(h, f))) for h in np.geomspace(a0, a1, 64) for f in (f0, f1)})
    scales = sorted({g for gsd in np.geomspace(g0, g1, 64) for g in CF.band_of(gsd)})
    return levels, sides, scales


def dem_stage(src, out, cfg, log):
    from nadirx import dem as DM
    dsrc = cfg.get("dem_src")
    dst = out / "dem"
    t = time.time()
    done = _done(dst / DM.OUT_NAME)
    try:
        if not done and (not dsrc or not Path(dsrc).is_dir() or not any(Path(dsrc).glob("*.tif"))):
            raise FileNotFoundError(f"DEM source tiles missing at {dsrc!r}")
        rep = (json.loads((dst / "dem.json").read_text()) if done else
               DM.build(dsrc, DM.map_bounds_ll(src, 0.0), dst, float(cfg.get("dem_margin_m", DM.MARGIN_M)), log))
        if not rep["coverage_map"]:
            raise DM.DemCoverageError(f"DEM has no usable coverage over the map: {dst}")
    except (FileNotFoundError, DM.DemCoverageError) as exc:
        if cfg.get("require_dem", True):
            # audit 5 Dec: stop here, minutes into prep, so a missing contest-region DEM is caught at freeze time (it used to turn the DEM off silently)
            raise RuntimeError(f"{exc}. The DEM is required (config require_dem): put the region's DEM tiles under models/dem, "
                               f"or set require_dem false to build without it") from exc
        log(f"ERROR {exc}: DEM OFF, continuing preprocessing (require_dem false)")
        return None
    if done:
        return rep
    g = Path(dsrc) / "geoid" / DM.GEOID_NAME
    if g.exists():
        import shutil
        (dst / "geoid").mkdir(exist_ok=True)
        shutil.copyfile(g, dst / "geoid" / DM.GEOID_NAME)
    _mark(dst / DM.OUT_NAME)
    log(f"dem done ({time.time() - t:.0f} s)")
    return rep


def prep(map_dir, out, cfg, log):
    files = _map_files(map_dir)
    _check_map_inputs(files, out, cfg, log, prep=True)
    src = single_source(files, out, log)
    log(f"map: {len(files)} file(s) -> {src}")
    import rasterio
    with rasterio.open(src) as s:
        epsg, res = s.crs.to_epsg(), abs(s.res[0])
    log(f"map CRS EPSG:{epsg}, {res:g} m per pixel")
    assert epsg and (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760), f"map CRS EPSG:{epsg} is not a UTM zone; the readers assume UTM"
    dem_stage(src, out, cfg, log)
    from coarse.map_reader import Pan
    lohi = out / "coarse_lohi.json"
    if not lohi.exists():
        t = time.time()
        p = Pan(src)
        _write_text_atomic(lohi, json.dumps(dict(lo=float(p.lo), hi=float(p.hi))))
        log(f"coarse stretch lo {float(p.lo)!r} hi {float(p.hi)!r} ({time.time() - t:.0f} s)")
    source = dict(src=src, src_rel=os.path.relpath(Path(src).resolve(), out.resolve()), epsg=epsg)
    _write_text_atomic(out / "source.json", json.dumps(source))
    check_pca_mode(out, cfg)
    fit_stock_pca(out, src, cfg, log)
    return src, epsg


def pca_mode(cfg):
    m = cfg.get("pca_fit", "first_batch")
    assert m in ("first_batch", "map_wide"), f"pca_fit {m!r}: first_batch | map_wide"
    return m


def check_pca_mode(out, cfg):
    """audit 5 Dec: a stock store keeps the PCA mode it was started with; mixing modes in one store would mix two PCA spaces."""
    root = Path(out) / "tokens_stock"
    if not root.exists():
        return
    built = json.load(open(root / "pca_fit.json"))["mode"] if (root / "pca_fit.json").exists() else (
        "first_batch" if any(root.glob("L*/band_*.done")) or any(root.glob("L*/pca.pt")) else None)
    assert built in (None, pca_mode(cfg)), f"{root} was built with pca_fit {built}; this run asks for {pca_mode(cfg)}: use a new output folder"


def fit_stock_pca(out, src, cfg, log, dev="cuda"):
    """audit 5 Dec, pca_fit map_wide: fit the stock PCA once, on real ground across the whole map at the lowest level the build needs, and save
    it with its record before any band is built. Shards and finish load it from there (so the stock store can also be split over GPUs)."""
    if pca_mode(cfg) != "map_wide":
        return
    root = Path(out) / "tokens_stock"
    if (root / "pca.pt").exists():
        return
    import torch
    from coarse.rankers import dino_tokens as PL
    from nadirx.coarse import MapPan
    deterministic()
    root.mkdir(parents=True, exist_ok=True)
    lh = json.load(open(Path(out) / "coarse_lohi.json"))
    sc = MapPan(src, lh["lo"], lh["hi"])
    lev = min(needed(cfg)[0])
    dev = dev if torch.cuda.is_available() else "cpu"
    ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], dev)
    t = time.time()
    mpp = PL.mpp_of(lev)
    pca, info = PL.fit_map_pca(sc, ext, mpp, PL.DEFAULTS["dims"], PL.DEFAULTS["facet"], int(cfg.get("workers", 4)), log=log)
    info.update(level=lev, first_batch_real_share=PL.first_batch_share(sc, ext, mpp), seconds=round(time.time() - t, 1))
    PL.save_pca(root / "pca.pt.tmp", pca)
    os.replace(root / "pca.pt.tmp", root / "pca.pt")
    _write_text_atomic(root / "pca_fit.json", json.dumps(info, indent=1))
    log(f"stock PCA (map_wide) saved: {info}")
    del ext
    if dev == "cuda":
        torch.cuda.empty_cache()


def deterministic():
    """audit 5 Dec: the organisers may rerun preprocessing to check it gives the same result: fixed seeds and deterministic GPU kernels."""
    import torch
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def units(out, src, cfg):
    from coarse.rankers import dino_tokens as PL
    from nadirx.coarse import MapPan
    levels, sides, scales = needed(cfg)
    u = [("fine",)]
    u += [("cfog", g) for g in scales]
    u += [("bank", side) for side in sides]
    lh = json.load(open(out / "coarse_lohi.json"))
    sc = MapPan(src, lh["lo"], lh["hi"])
    for lev in levels:
        u += [("tok", lev, b) for b in range(PL.Store.n_bands(sc, PL.Dino, lev))]
    return u, sc


def build(out, src, models, cfg, log, shard=(0, 1), dev="cuda"):
    import torch
    i, n = shard
    deterministic()
    allu, sc = units(out, src, cfg)
    mine = allu[i::n]
    log(f"shard {i}/{n}: {len(mine)} of {len(allu)} units")
    name = cfg.get("map_name", "map")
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
    toks = [x for x in mine if x[0] == "tok" and not _done(out / "tokens_stock" / f"L{x[1]}")]
    if not sides and not toks:
        return
    workers = int(cfg.get("workers", 4))
    ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], dev)
    if sides:
        heads = DS.Heads(ext, models["heads_dir"], dev)
        desc = DS.Descriptors(ext, heads, dev)
        for side in sides:
            d = out / "bank" / str(side)
            t = time.time()
            desc.write(d, sc, side, workers, log)
            quantize_bank(d)
            _mark(d)
            log(f"bank {side} m done ({time.time() - t:.0f} s)")
        del desc, heads
    pcas = stock_pcas(out, dev)
    for lev in sorted({x[1] for x in toks}):
        d = out / "tokens_stock" / f"L{lev}"
        t = time.time()
        if n == 1:
            PL.Store.write(d, sc, ext, lev, pcas, workers, log, PL.DEFAULTS["facet"])
            _mark(d)
        else:
            PL.Store.write(d, sc, ext, lev, pcas, workers, log, PL.DEFAULTS["facet"], bands=[x[2] for x in toks if x[1] == lev])
        log(f"tokens_stock L{lev} shard {i}/{n} done ({time.time() - t:.0f} s)")
        if dev == "cuda":
            torch.cuda.empty_cache()


def stock_pcas(out, dev):
    from coarse.rankers import dino_tokens as PL
    root = out / "tokens_stock"
    if (root / "pca.pt").exists():      # pca_fit map_wide: fitted on the whole map in prep, before any band
        return {PL.DEFAULTS["facet"]: PL.Store.load_pca(root, dev)}
    # first_batch: one PCA for every level, fitted on the first batch of the first level built and saved with its first band (so a resume
    # reloads it). Lowest level by number (audit 5 Dec: sorted() on names put L10 before L2)
    made = sorted((p for p in root.glob("L*/pca.pt") if p.parent.name[1:].isdigit()), key=lambda p: int(p.parent.name[1:]))
    return {PL.DEFAULTS["facet"]: PL.Store.load_pca(made[0].parent, dev)} if made else {}


def finish(out, src, epsg, models, cfg, log, t_all, dev="cuda"):
    from coarse.rankers import dino_tokens as PL
    allu, sc = units(out, src, cfg)
    for x in allu:
        p = {"fine": lambda: out / "fine" / "reference_map" / cfg.get("map_name", "map") / "ref.tif",
             "cfog": lambda: out / "cfog" / f"pan_{x[1]:g}", "bank": lambda: out / "bank" / str(x[1])}.get(x[0])
        assert p is None or _done(p()), f"unit {x} not built"
    levels, sides, scales = needed(cfg)
    ext = None
    for lev in levels:
        d = out / "tokens_stock" / f"L{lev}"
        if not _done(d):
            if ext is None:
                ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], "cpu")
            PL.Store.finish(d, sc, ext, lev, stock_pcas(out, "cpu"), log, PL.DEFAULTS["facet"])
            _mark(d)
    dj = out / "dem" / "dem.json"
    man = dict(built=time.strftime("%Y-%m-%d %H:%M:%S %z"), source=src, source_rel=os.path.relpath(Path(src).resolve(), out.resolve()), epsg=epsg, levels=levels, sides=sides,
               cfog_scales=scales, cfg=cfg, dem=json.load(open(dj)) if dj.exists() else None, dem_on=dj.exists(),
               pca_fit=json.load(open(out / "tokens_stock" / "pca_fit.json")) if (out / "tokens_stock" / "pca_fit.json").exists() else None,
               models={k: _sha(v) for k, v in models.items() if os.path.isfile(v)}, seconds=time.time() - t_all,
               code={f: _sha(ROOT / f) for f in CODE_FILES},
               bytes=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()))
    json.dump(man, open(out / "manifest.json", "w"), indent=1)
    log(f"preprocess done: {man['bytes'] / 1e9:.2f} GB in {man['seconds'] / 3600:.2f} h (this stage's process; shards log their own times)")
    return man


def run(map_dir, out, models, cfg=None, dev="cuda", stage="all", shard=(0, 1)):
    cfg = cfg or {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = _log(out)
    t_all = time.time()
    if stage in ("all", "prep"):
        src, epsg = prep(map_dir, out, cfg, log)
        levels, sides, scales = needed(cfg)
        log(f"to build: token levels {levels}, bank sides {sides}, CFOG scales {scales}; "
            f"{len(units(out, src, cfg)[0])} units")
    else:
        sj = json.load(open(out / "source.json"))
        src, epsg = sj["src"], sj["epsg"]
        if (out / "map_inputs.json").exists():
            _check_map_inputs(_map_files(map_dir), out, cfg, log, prep=False)
    if stage == "prep":
        return None
    if stage in ("all", "build"):
        build(out, src, models, cfg, log, shard if stage == "build" else (0, 1), dev)
    if stage in ("all", "finish"):
        return finish(out, src, epsg, models, cfg, log, t_all, dev)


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
    ap.add_argument("--dem-only", action="store_true", help="only the dem/ step, into an existing preprocess folder (its manifest names the map)")
    ap.add_argument("--stage", default="all", choices=("all", "prep", "build", "finish"),
                    help="all, or a split build: prep (map, offline DEM, stretch), then build x n at once, then finish")
    ap.add_argument("--shard", default="0/1", help="i/n with --stage build: this process builds units i, i + n, i + 2n, ...")
    ap.add_argument("--pca-fit", choices=("first_batch", "map_wide"), default=None, help="stock-token PCA (default: the config's pca_fit)")
    a = ap.parse_args()
    c = C.load(a.config)
    pc = dict(dem_src=str(Path(c["models"]) / "dem"), require_dem=bool(c["require_dem"]), pca_fit=a.pca_fit or c["pca_fit"])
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
