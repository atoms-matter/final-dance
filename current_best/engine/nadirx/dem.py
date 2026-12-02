"""DEM provisioning for the fine stage's height-above-ground path (fine_bs/nadir/dem_height.py, cfg fine_over dem_height / image_tilt_dem).

Three steps, each with one owner:
  1. fetch   (tools/dem_fetch.py, BEFORE the freeze, network allowed): the Copernicus GLO-30 1 x 1 deg tiles that cover the released map
             plus a margin -> <models>/dem/*.tif + SOURCES.json (url, sha256, licence). Declared public data, shipped inside models/.
  2. build   (nadirx/preprocess.py, OFFLINE, automatic): those tiles mosaicked and cut to the map's bounds plus the same margin ->
             <preprocess>/dem/dem.tif (EPSG:4326, float32, NaN = no data) + dem.json (coverage, range, sources). Never reads the network.
  3. resolve (nadirx/pipeline.py, at start-up): a DEM feature switched on in the config uses fine_over dem_dir when that folder exists,
             else <preprocess>/dem. No DEM found -> the DEM features are switched off and the log says so (frames are still answered).

Heights: GLO-30 is a surface model (buildings, canopy) in metres above the EGM2008 geoid. The metadata's alt_takeoff_pt_dem must be on a
compatible datum; the engine's takeoff_elev_check_m test catches a gross mismatch, not a few metres.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MARGIN_M = 20000.0     # prior within 5 km of truth, candidate crops a few hundred m beyond, the take-off check samples +-15 km of the prior
PRODUCTS = {
    "glo30": ("https://copernicus-dem-30m.s3.amazonaws.com", "10"),
    "glo90": ("https://copernicus-dem-90m.s3.amazonaws.com", "30"),
}
ATTRIBUTION = ("Copernicus DEM GLO-30 / GLO-90: produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and "
               "Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. Free licence: "
               "https://spacedata.copernicus.eu/collections/copernicus-digital-elevation-model")
OUT_NAME = "dem.tif"


class DemCoverageError(ValueError):
    """The submitted DEM has no usable coverage of the map."""


def tile_name(lat, lon, product="glo30"):
    """SW corner (integer degrees) -> the AWS tile id, e.g. Copernicus_DSM_COG_10_N27_00_E071_00_DEM."""
    res = PRODUCTS[product][1]
    return f"Copernicus_DSM_COG_{res}_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM"


def tile_url(lat, lon, product="glo30"):
    n = tile_name(lat, lon, product)
    return f"{PRODUCTS[product][0]}/{n}/{n}.tif"


def map_files(path):
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(q for q in p.rglob("*") if q.suffix.lower() in (".tif", ".tiff", ".vrt"))


def map_bounds_ll(path, margin_m=MARGIN_M):
    """Map GeoTIFF(s) / VRT (a file or a folder) -> (west, south, east, north) in degrees, widened by margin_m on every side."""
    import rasterio
    from rasterio.warp import transform_bounds
    w = s = math.inf
    e = n = -math.inf
    for f in map_files(path):
        with rasterio.open(f) as src:
            b = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
        w, s, e, n = min(w, b[0]), min(s, b[1]), max(e, b[2]), max(n, b[3])
    if not math.isfinite(w):
        raise FileNotFoundError(f"no map GeoTIFF / VRT under {path}")
    return widen((w, s, e, n), margin_m)


def widen(b, margin_m):
    w, s, e, n = b
    dla = margin_m / 111320.0
    dlo = margin_m / (111320.0 * max(0.05, math.cos(math.radians(max(abs(s), abs(n)) + dla))))
    return (max(-180.0, w - dlo), max(-90.0, s - dla), min(180.0, e + dlo), min(90.0, n + dla))


def tiles_for(b):
    """Bounds (w, s, e, n) -> SW corners (lat, lon) of every 1 x 1 deg tile they touch."""
    w, s, e, n = b
    return [(la, lo) for la in range(math.floor(s), math.ceil(n)) for lo in range(math.floor(w), math.ceil(e))]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(b, out, product="glo30", log=print):
    """Download the tiles covering bounds b into out (development / freeze time only: this is the one function that uses the network).
    A tile the mirror does not have (open sea, or not released publicly) is recorded as missing, not an error. -> SOURCES dict."""
    import urllib.error
    import urllib.request
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src = json.loads((out / "SOURCES.json").read_text()) if (out / "SOURCES.json").exists() else dict(tiles={}, missing=[])
    src.update(product=product, attribution=ATTRIBUTION, datum="EGM2008 geoid heights (m), WGS84 horizontal", bounds=list(b))
    for la, lo in tiles_for(b):
        name = tile_name(la, lo, product)
        dst = out / f"{name}.tif"
        if dst.exists() and src["tiles"].get(dst.name, {}).get("sha256") == sha256(dst):
            continue
        url = tile_url(la, lo, product)
        try:
            tmp = dst.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dst)
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                log(f"dem: {name} not on the mirror (HTTP {exc.code}): sea or not public; recorded as missing")
                if name not in src["missing"]:
                    src["missing"].append(name)
                continue
            raise
        src["tiles"][dst.name] = dict(url=url, sha256=sha256(dst), bytes=dst.stat().st_size)
        log(f"dem: {name} {dst.stat().st_size / 1e6:.1f} MB")
    gp = out / "geoid" / GEOID_NAME      # a subfolder: the tile globs (*.tif) must never pick the geoid up as terrain
    if not gp.exists():
        gp.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(GEOID_URL, gp)
    src["geoid"] = dict(file=f"geoid/{GEOID_NAME}", url=GEOID_URL, sha256=sha256(gp), use="cfg takeoff_datum ellipsoid only")
    (out / "SOURCES.json").write_text(json.dumps(src, indent=1))
    return src


def build(src_dir, b_map, dst_dir, margin_m=MARGIN_M, log=print):
    """Offline: the tiles in src_dir mosaicked and cut to the map bounds b_map (w, s, e, n, NOT yet widened) plus margin_m ->
    dst_dir/dem.tif + dem.json. Coverage is reported over the map itself and over the margin. -> the report dict."""
    import rasterio
    from rasterio.merge import merge
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    files = sorted(p for p in src_dir.glob("*.tif"))
    if not files:
        raise FileNotFoundError(f"no DEM tiles (*.tif) in {src_dir}")
    b = widen(b_map, margin_m)
    ds = [rasterio.open(p) for p in files]
    try:
        keep = [d for d in ds if not (d.bounds.right <= b[0] or d.bounds.left >= b[2] or d.bounds.top <= b[1] or d.bounds.bottom >= b[3])]
        if not keep:
            raise DemCoverageError(f"no DEM tile in {src_dir} overlaps the map {tuple(round(x, 4) for x in b_map)}")
        for d in keep:
            assert d.crs is not None and d.crs.to_epsg() == 4326, f"{d.name}: DEM tiles must be EPSG:4326 (GLO-30 is), not {d.crs}"
        res = min(abs(d.res[0]) for d in keep), min(abs(d.res[1]) for d in keep)
        # cut on the tiles' own grid: bounds off that grid make merge resample every cell by up to half a cell (1 m+ on a slope)
        x0, y0 = keep[0].transform.c, keep[0].transform.f
        b = (x0 + math.floor((b[0] - x0) / res[0]) * res[0], y0 + math.floor((b[1] - y0) / res[1]) * res[1],
             x0 + math.ceil((b[2] - x0) / res[0]) * res[0], y0 + math.ceil((b[3] - y0) / res[1]) * res[1])
        arr, tr = merge(keep, bounds=b, res=res, nodata=np.nan, dtype="float32")
        nods = {d.nodata for d in keep if d.nodata is not None and not (isinstance(d.nodata, float) and math.isnan(d.nodata))}
    finally:
        for d in ds:
            d.close()
    a = arr[0].astype(np.float32)
    for v in nods:
        a[a == v] = np.nan
    a[(a < -500) | (a > 9000)] = np.nan       # no real surface lies outside this; a filler value would otherwise pass as ground
    dst_dir.mkdir(parents=True, exist_ok=True)
    prof = dict(driver="GTiff", count=1, dtype="float32", width=a.shape[1], height=a.shape[0], crs="EPSG:4326", transform=tr,
                nodata=float("nan"), tiled=True, blockxsize=256, blockysize=256, compress="deflate")
    with rasterio.open(dst_dir / OUT_NAME, "w", **prof) as o:
        o.write(a, 1)

    def cover(bb):
        ca, ra = ~tr * (bb[0], bb[3])      # (column, row) of the north-west corner
        cb, rb = ~tr * (bb[2], bb[1])      # and of the south-east corner
        x0, x1 = int(max(0, math.floor(ca))), int(min(a.shape[1], math.ceil(cb)))
        y0, y1 = int(max(0, math.floor(ra))), int(min(a.shape[0], math.ceil(rb)))
        sub = a[y0:y1, x0:x1]
        return float(np.isfinite(sub).mean()) if sub.size else 0.0
    fin = a[np.isfinite(a)]
    rep = dict(file=OUT_NAME, bounds_map=list(b_map), bounds=list(b), margin_m=margin_m, shape=list(a.shape), res_deg=list(res),
               coverage_map=round(cover(b_map), 5), coverage_margin=round(cover(b), 5),
               min_m=float(fin.min()) if fin.size else None, max_m=float(fin.max()) if fin.size else None,
               sources={p.name: sha256(p) for p in files if any(p.name == Path(d.name).name for d in keep)},
               declared=json.loads((src_dir / "SOURCES.json").read_text()) if (src_dir / "SOURCES.json").exists() else None,
               bytes=(dst_dir / OUT_NAME).stat().st_size, sha256=sha256(dst_dir / OUT_NAME))
    (dst_dir / "dem.json").write_text(json.dumps(rep, indent=1))
    msg = f"dem: {a.shape[1]} x {a.shape[0]} cells, map coverage {rep['coverage_map']:.3f}, margin coverage {rep['coverage_margin']:.3f}, " \
          f"{rep['min_m']} .. {rep['max_m']} m, {rep['bytes'] / 1e6:.1f} MB"
    log(msg if rep["coverage_map"] >= 0.99 else "WARNING " + msg + " (frames over the holes keep the metadata height)")
    return rep


def gate_height(h, h_ref, min_change):
    """cfg dem_min_change: keep a DEM height only if it moves the frame's height by at least a fraction min_change in log terms, else keep the
    metadata height (no measurable height error to correct, and every correction re-renders the query). h_ref is the height above take-off.
    Generalises dem_gate_m (an absolute ground-vs-take-off gate) to a relative one; 0/None disables it."""
    if not min_change or not h or not h_ref or h <= 0 or h_ref <= 0:
        return h
    return h_ref if abs(math.log(h / h_ref)) < float(min_change) else h


def choose_takeoff_datum(height, n, dem_range, tol):
    """Which reading of alt_takeoff_pt_dem is consistent with the DEM near the prior? -> (datum, height_to_use, info).
    height is the value as given (orthometric reading); n is the geoid separation at the prior (None: no geoid, nothing to test).
    Rarely decisive: on rugged terrain the relief over 10 km exceeds |n|, so both readings fit and the organiser convention (orthometric)
    stands. It fires only when the given value cannot be a surface height there but its geoid-converted twin can."""
    o = float(height)
    e = None if n is None else float(height) - float(n)
    lo, hi = float(dem_range[0]) - float(tol), float(dem_range[1]) + float(tol)
    ok_o, ok_e = lo <= o <= hi, e is not None and lo <= e <= hi
    info = dict(given=round(o, 1), n=None if n is None else round(float(n), 1), converted=None if e is None else round(e, 1),
                dem_range=[round(lo, 1), round(hi, 1)], orthometric_ok=ok_o, ellipsoid_ok=ok_e)
    if ok_e and not ok_o:
        return "ellipsoid", e, dict(info, choice="ellipsoid")
    return "orthometric", o, dict(info, choice="orthometric" if ok_o else "orthometric_implausible")


GEOID_NAME = "us_nga_egm96_15.tif"      # PROJ CDN, NGA EGM96 geoid heights on a 15' grid (2.7 MB, public domain)
GEOID_URL = "https://cdn.proj.org/" + GEOID_NAME


class Geoid:
    """N(lat, lon) = ellipsoid minus geoid height (m), bilinear on the EGM96 15' grid; EGM2008 (GLO-30's datum) agrees to ~1 m at this scale.
    A take-off elevation on the WGS84 ellipsoid h becomes a DEM-compatible orthometric height H = h - N."""

    def __init__(self, path):
        import rasterio
        with rasterio.open(path) as s:
            self.a, self.t = s.read(1).astype(np.float64), s.transform

    def N(self, lat, lon):
        col, row = ~self.t * (((lon + 180.0) % 360.0) - 180.0, lat)
        x, y = col - 0.5, row - 0.5
        c0, r0 = min(max(int(math.floor(x)), 0), self.a.shape[1] - 2), min(max(int(math.floor(y)), 0), self.a.shape[0] - 2)
        fx, fy = min(max(x - c0, 0.0), 1.0), min(max(y - r0, 0.0), 1.0)
        q = self.a[r0:r0 + 2, c0:c0 + 2]
        return float(q[0, 0] * (1 - fx) * (1 - fy) + q[0, 1] * fx * (1 - fy) + q[1, 0] * (1 - fx) * fy + q[1, 1] * fx * fy)


def resolve(dem_dir, preprocess):
    """The DEM folder the engine should load: the configured one if it holds a *.tif, else <preprocess>/dem; None if neither."""
    for d in ([Path(dem_dir)] if dem_dir else []) + [Path(preprocess) / "dem"]:
        if d.is_file() and d.suffix.lower() in (".tif", ".tiff"):
            return d
        if d.is_dir() and any(d.glob("*.tif")):
            return d
    return None
