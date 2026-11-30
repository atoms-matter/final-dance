"""Per-tile absolute shift of the supplied map, by co-registration with Sentinel-2 L2A (audit 19 Nov 2026; default off).

Why: the organisers' map is orthorectified WITHOUT ground control points, so each tile can carry an unknown absolute shift (dev2: about 3-7 m).
Sentinel-2 has an independent absolute geolocation of a few metres. On dev2 the correction scored +0.0088 by replay (4/5 spatial folds positive).

What: for every map tile (a GeoTIFF in the map folder), a grid of 3 km windows; the tile averaged to 10 m; Sentinel-2 (red + nir) / 2 on the same
UTM grid from the public AWS Earth Search STAC (COGs read by HTTP range requests); sub-pixel phase correlation; per-tile median over windows with
correlation > 0.6 and over up to 2 cloud-free dates near the tile's acquisition date. Output: {"blocks": [...]} for the engine's `map_shift`
(fine_bs/nadir/ir_engine.py map_shift: content drawn at +v, the answer moves by -v), the top tile of the VRT first.

NEEDS NETWORK during preprocessing (organiser question). Declared data: Copernicus Sentinel-2 L2A (free and open, attribution).
Usage: python -m nadirx.s2coreg --map /data/map --out /data/preprocess/map_shift.json"""
import argparse, json, statistics as st, sys

import numpy as np


def tile_shift(path, win_m=3000.0, max_dates=2, min_corr=0.6, log=print):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    from pystac_client import Client
    from skimage.registration import phase_cross_correlation
    src = rasterio.open(path)
    crs, (l, b, r, t) = src.crs, src.bounds
    lon0, lat0, lon1, lat1 = transform_bounds(crs, "EPSG:4326", l, b, r, t)
    items = sorted(Client.open("https://earth-search.aws.element84.com/v1").search(collections=["sentinel-2-l2a"], bbox=[lon0, lat0, lon1, lat1],
                   datetime="2022-01-01/2026-12-31", query={"eo:cloud_cover": {"lt": 1}}, max_items=60).items(), key=lambda it: it.properties.get("eo:cloud_cover", 99))
    scenes, seen = [], set()
    for it in items:
        ep = it.properties.get("proj:epsg") or int(str(it.properties.get("proj:code", "EPSG:0")).split(":")[-1])
        d = it.properties["datetime"][:10]
        if ep == crs.to_epsg() and d not in seen:
            seen.add(d); scenes.append(it)
        if len(scenes) >= max_dates:
            break
    n = int(win_m / 10)
    E, N = [], []
    hd = {}
    for cx in np.arange(l + win_m, r - win_m, win_m):
        for cy in np.arange(b + win_m, t - win_m, win_m):
            wb = (cx - win_m / 2, cy - win_m / 2, cx + win_m / 2, cy + win_m / 2)
            c = src.read(1, window=from_bounds(*wb, src.transform), out_shape=(n, n), resampling=Resampling.average, boundless=True, fill_value=0).astype(np.float64)
            if (c <= 0).mean() > 0.01 or c.std() < 1e-6:
                continue
            c = (c - c.mean()) / c.std()
            for it in scenes:
                for band in ("red", "nir"):
                    hd.setdefault((it.id, band), rasterio.open(it.assets[band].href))
                a = [hd[(it.id, bd)].read(1, window=from_bounds(*wb, hd[(it.id, bd)].transform), out_shape=(n, n), resampling=Resampling.bilinear, boundless=True,
                                          fill_value=0).astype(np.float64) for bd in ("red", "nir")]
                s = 0.5 * (a[0] + a[1])
                if (s <= 0).mean() > 0.01:
                    continue
                s = (s - s.mean()) / s.std()
                sh, _, _ = phase_cross_correlation(s, c, upsample_factor=50, normalization=None)
                cc = float(np.corrcoef(np.roll(np.roll(c, int(round(sh[0])), 0), int(round(sh[1])), 1)[5:-5, 5:-5].ravel(), s[5:-5, 5:-5].ravel())[0, 1])
                if cc > min_corr:
                    E.append(-sh[1] * 10.0); N.append(sh[0] * 10.0)
    lat_b = transform_bounds(crs, "EPSG:4326", l, b, r, t)
    log(f"{path}: {len(E)} window fits from {len(scenes)} S2 dates")
    if len(E) < 3:
        return None
    return dict(tile=str(path), lat_min=lat_b[1], lat_max=lat_b[3], lon_min=lat_b[0], lon_max=lat_b[2], east_m=float(st.median(E)), north_m=float(st.median(N)), n=len(E))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="folder of map GeoTIFFs (the VRT order: later files on top)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from nadirx.preprocess import map_files
    files = map_files(a.map)
    blocks = [x for x in (tile_shift(p, log=lambda m: print(m, file=sys.stderr)) for p in reversed(files)) if x]     # top of the VRT first
    json.dump(dict(source="Sentinel-2 L2A co-registration (nadirx/s2coreg.py)", blocks=blocks), open(a.out, "w"), indent=1)
    print(json.dumps(blocks, indent=1))


if __name__ == "__main__":
    main()
