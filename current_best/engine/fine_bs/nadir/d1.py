"""Organiser dev data "d1" (320 x 256 raw16 thermal PNGs + metadata.csv, one camera; a 6-band uint16 Pleiades Neo GeoTIFF in UTM) -> the engine's formats.

Queries: metadata.csv columns filename, lat_sc, lon_sc (the organiser's "prior" = the ground truth here: NEVER read), lat_gtruth, lon_gtruth (scoring only), alt (above take-off), alt_takeoff_pt_dem,
yaw / pitch / roll (degrees, 0-360), cam_fx, cam_fy, cam_cx, cam_cy, cam_k1, cam_k2, cam_k3, cam_p1, cam_p2 (OpenCV model). The attitude is the revised-PS body attitude (nadir.position:
pitch = roll = 0 is nadir, image up = yaw + 180; checked against the satellite on 48 frames). The frames are distorted (k1 = -0.26), so the loader writes undistorted 16-bit PNGs with a pinhole
K (same size, f = mean(fx, fy), the CSV principal point) and dist = None, which is what the engine's resize / rotation and the planar PnP assume. Height above ground = alt + takeoff dem - ground
elevation; with no DEM the ground is taken at the take-off elevation (ground_elev_m=None), i.e. height = alt.

Reference: the satellite is read by windows (never whole) and written as an 8-bit RGB GeoTIFF (bands 1-3 = R, G, B, ONE common linear stretch, nodata 0, tiled, uncompressed, same CRS) at a working gsd,
which nadir.thermal.ThermalMap reads (UTM zone 43N: export NADIR_UTM_LON0=75 before importing nadir.thermal).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CSV_COLUMNS = ("filename", "lat_gtruth", "lon_gtruth", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2")


def read_metadata(path):
    df = pd.read_csv(path)
    miss = [c for c in CSV_COLUMNS if c not in df.columns]
    if miss:
        raise ValueError(f"metadata.csv: missing columns {miss}")
    return df


def camera_of(row):
    """(K, dist) of the CSV row: OpenCV order dist = (k1, k2, p1, p2, k3)."""
    K = np.array([[row["cam_fx"], 0, row["cam_cx"]], [0, row["cam_fy"], row["cam_cy"]], [0, 0, 1.0]])
    return K, np.array([row["cam_k1"], row["cam_k2"], row["cam_p1"], row["cam_p2"], row["cam_k3"]])


def undistort(img, K, dist):
    """The frame as a pinhole image of the same size: f = mean(fx, fy) on the CSV principal point. Returns (image, K_new); dtype kept (uint16 stays raw16)."""
    Kn = K.copy()
    Kn[0, 0] = Kn[1, 1] = (K[0, 0] + K[1, 1]) / 2
    return cv2.undistort(img, K, dist, None, Kn), Kn


def undistort_full(img, K, dist, margin=2):
    """Like undistort(), but the output canvas holds the whole field the camera saw (default-off option, GitHub issue 15): a barrel-distorted frame covers a wider field than the same-size pinhole image
    (d1: 91 deg horizontal raw vs 77 deg kept). Same f = mean(fx, fy) as undistort(), so the metric scale logic is unchanged; the principal point moves by the canvas offset. The canvas spans the mid-edge
    extents of the raw frame (the corners reach further but are slivers); pixels outside the raw field are 0 (nodata). Returns (image, K_new)."""
    h, w = img.shape[:2]
    Kn = K.copy()
    Kn[0, 0] = Kn[1, 1] = (K[0, 0] + K[1, 1]) / 2
    mids = np.array([[0, (h - 1) / 2], [w - 1, (h - 1) / 2], [(w - 1) / 2, 0], [(w - 1) / 2, h - 1]], np.float64).reshape(-1, 1, 2)
    u = cv2.undistortPoints(mids, K, dist, P=Kn).reshape(-1, 2)
    x0, x1 = np.floor(u[:2, 0].min()) - margin, np.ceil(u[:2, 0].max()) + margin
    y0, y1 = np.floor(u[2:, 1].min()) - margin, np.ceil(u[2:, 1].max()) + margin
    x0, y0 = min(x0, 0.0), min(y0, 0.0)
    x1, y1 = max(x1, w - 1.0), max(y1, h - 1.0)
    W, H = int(x1 - x0 + 1), int(y1 - y0 + 1)
    Kf = Kn.copy()
    Kf[0, 2] -= x0
    Kf[1, 2] -= y0
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, Kf, (W, H), cv2.CV_32FC1)
    return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0), Kf


def simulate_prior(lat, lon, rng, max_m, to_xy, from_xy, bounds_xy):
    """GT + a random offset (uniform over the disk of radius max_m), clipped into the map extent bounds_xy = (x0, y0, x1, y1) of the projected coordinates (to_xy / from_xy: lat/lon <-> map x/y)."""
    r, a = max_m * np.sqrt(rng.random()), rng.random() * 2 * np.pi
    x, y = to_xy(lon, lat)
    x, y = np.clip(x + r * np.cos(a), bounds_xy[0], bounds_xy[2]), np.clip(y + r * np.sin(a), bounds_xy[1], bounds_xy[3])
    lo, la = from_xy(x, y)
    return float(la), float(lo)


def build_queries(d1_dir, out_dir, prior=None, ground_elev_m=None, limit=None, full_fov=False):
    """<out_dir>/images/<stem>.png (undistorted raw16), <out_dir>/queries.json (truth-free manifest rows; prior = None or {name: (lat, lon)} adds prior_lat / prior_lon), <out_dir>/gt.json
    (scoring only: gt_lat, gt_lon) and <out_dir>/meta.json (alt, pitch, roll wrapped to +-180: for the breakdowns). Returns the rows."""
    d1_dir, out_dir = Path(d1_dir), Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    df = read_metadata(d1_dir / "metadata.csv")
    rows, gt, meta = [], {}, {}
    for _, r in (df if limit is None else df.head(limit)).iterrows():
        stem = Path(r["filename"]).stem
        raw = cv2.imread(str(d1_dir / r["filename"]), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16:
            raise ValueError(f"{r['filename']}: expected a 16-bit PNG")
        K, dist = camera_of(r)
        und, Kn = (undistort_full if full_fov else undistort)(raw, K, dist)  # full_fov (default off): the whole field the camera saw, same f, bigger canvas
        cv2.imwrite(str(out_dir / "images" / f"{stem}.png"), und)
        ground = r["alt_takeoff_pt_dem"] if ground_elev_m is None else ground_elev_m
        h, w = raw.shape
        row = dict(name=stem, image=f"images/{stem}.png", camera=dict(width=int(und.shape[1]), height=int(und.shape[0]), f_px=float(Kn[0, 0]), cx=float(Kn[0, 2]), cy=float(Kn[1, 2]), dist=None),
                   attitude_deg=dict(yaw=float(r["yaw"]), pitch=float(r["pitch"]), roll=float(r["roll"])), height_takeoff_m=float(r["alt"]),
                   height_agl_m=float(r["alt"] + r["alt_takeoff_pt_dem"] - ground), takeoff_elev_m=float(r["alt_takeoff_pt_dem"]))
        if prior is not None:
            row.update(prior_lat=prior[stem][0], prior_lon=prior[stem][1])
        rows.append(row)
        gt[stem] = dict(gt_lat=float(r["lat_gtruth"]), gt_lon=float(r["lon_gtruth"]))
        meta[stem] = dict(alt=float(r["alt"]), pitch=float((r["pitch"] + 180) % 360 - 180), roll=float((r["roll"] + 180) % 360 - 180), yaw=float(r["yaw"]))
    (out_dir / "queries.json").write_text(json.dumps(rows))
    (out_dir / "gt.json").write_text(json.dumps(gt))
    (out_dir / "meta.json").write_text(json.dumps(meta))
    return rows


def band_indexes(ds):
    """Bands read as R, G, B: 1-3 of a multi-band tif; the one band of a panchromatic tif (Cartosat-3 pan) three times."""
    return [1, 2, 3] if ds.count >= 3 else [1, 1, 1]


def _pan_percentiles(src, height, width, percentiles, repeat):
    """Percentiles of a decimated unsigned PAN raster. Match the legacy RGB sample
    multiplicity when requested, with a bounded histogram and output row blocks."""
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    bins = np.iinfo(src.dtypes[0]).max + 1
    counts = np.zeros(bins, dtype=np.int64)
    block = max(1, min(height, (1 << 20) // width))
    for start in range(0, height, block):
        n = min(block, height - start)
        top = start * src.height / height
        bottom = (start + n) * src.height / height
        values = src.read(1, window=Window(0, top, src.width, bottom-top),
                          out_shape=(n, width), resampling=Resampling.average)
        counts += np.bincount(values.ravel(), minlength=bins)
    counts[0] = 0
    cumulative = np.cumsum(counts) * repeat
    if cumulative[-1] == 0:
        raise ValueError("reference map has no valid sampled PAN pixels")
    ranks = np.asarray(percentiles) / 100.0 * (cumulative[-1] - 1)
    lower = np.searchsorted(cumulative, np.floor(ranks).astype(np.int64), side="right")
    upper = np.searchsorted(cumulative, np.ceil(ranks).astype(np.int64), side="right")
    return tuple(lower + (upper-lower) * (ranks-np.floor(ranks)))


def stretch_limits(src, overview=16, lo_pct=1.0, hi_pct=99.5):
    """ONE common (lo, hi) for bands 1-3 from a decimated read of the valid (non-zero) pixels."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(src) as s:
        height, width = max(1, s.height // overview), max(1, s.width // overview)
        if s.count == 1 and s.dtypes[0] in ("uint8", "uint16"):
            return _pan_percentiles(s, height, width, (lo_pct, hi_pct), repeat=3)
        a = s.read(band_indexes(s), out_shape=(3, height, width), resampling=Resampling.average).astype(np.float32)
    v = a[:, a.min(0) > 0]
    return float(np.percentile(v, lo_pct)), float(np.percentile(v, hi_pct))


def build_rgb_reference(src, dst, gsd=0.5, block_rows=512, limits=None):
    """Windowed (block_rows output rows at a time) 8-bit RGB copy of a multi-band satellite GeoTIFF at `gsd` m/px, same CRS, north-up grid. 0 = nodata (valid pixels are clipped to >= 1)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.windows import Window
    lo, hi = limits or stretch_limits(src)
    with rasterio.open(src) as s:
        k = gsd / s.res[0]
        W, H = int(s.width / k), int(s.height / k)
        prof = dict(driver="GTiff", count=3, dtype="uint8", width=W, height=H, crs=s.crs, transform=Affine(gsd, 0, s.bounds.left, 0, -gsd, s.bounds.top), nodata=0,
                    tiled=True, blockxsize=256, blockysize=256, photometric="RGB")
        with rasterio.open(dst, "w", **prof) as d:
            for r0 in range(0, H, block_rows):
                n = min(block_rows, H - r0)
                a = s.read(band_indexes(s), window=Window(0, r0 * k, W * k, n * k), out_shape=(3, n, W), resampling=Resampling.average).astype(np.float32)
                valid = a.min(0) > 0
                u = np.clip((a - lo) / (hi - lo) * 254 + 1, 1, 255).astype(np.uint8) * valid
                d.write(u, window=Window(0, r0, W, n))
    Path(str(dst) + ".json").write_text(json.dumps(dict(src=str(src), gsd=gsd, lo=lo, hi=hi, width=W, height=H)))
    return dict(lo=lo, hi=hi, width=W, height=H)
