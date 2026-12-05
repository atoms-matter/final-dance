import hashlib
import json
import math
from pathlib import Path

import numpy as np

MARGIN_M = 20000.0
OUT_NAME = "dem.tif"


class DemCoverageError(ValueError):
    pass


def map_files(path):
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(q for q in p.rglob("*") if q.suffix.lower() in (".tif", ".tiff", ".vrt"))


def map_bounds_ll(path, margin_m=MARGIN_M):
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


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(src_dir, b_map, dst_dir, margin_m=MARGIN_M, log=print):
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
    a[(a < -500) | (a > 9000)] = np.nan
    dst_dir.mkdir(parents=True, exist_ok=True)
    prof = dict(driver="GTiff", count=1, dtype="float32", width=a.shape[1], height=a.shape[0], crs="EPSG:4326", transform=tr,
                nodata=float("nan"), tiled=True, blockxsize=256, blockysize=256, compress="deflate")
    with rasterio.open(dst_dir / OUT_NAME, "w", **prof) as o:
        o.write(a, 1)

    def cover(bb):
        ca, ra = ~tr * (bb[0], bb[3])
        cb, rb = ~tr * (bb[2], bb[1])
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


GEOID_NAME = "us_nga_egm96_15.tif"


def resolve(dem_dir, preprocess):
    for d in ([Path(dem_dir)] if dem_dir else []) + [Path(preprocess) / "dem"]:
        if d.is_file() and d.suffix.lower() in (".tif", ".tiff"):
            return d
        if d.is_dir() and any(d.glob("*.tif")):
            return d
    return None
