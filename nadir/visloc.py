"""UAV-VisLoc access, written against data/raw/UAV-VisLoc/README_dataset.txt and the real files.

Layout:  <root>/satellite_coordinates_range.csv        mapname, LT_lat_map, LT_lon_map, RB_lat_map, RB_lon_map, region
         <root>/NN/NN.csv                              num, filename, date, lat, lon, height, Omega, Kappa, Phi1, Phi2
         <root>/NN/drone/NN_xxxx.JPG, <root>/NN/satelliteNN.tif
- lat/lon in NN.csv = centre of the drone image. Omega = pitch, Kappa = roll, Phi1 = yaw (more reliable than Phi2).
- Satellite tifs are plain GeoTIFFs in lat/lon degrees (~2.68e-6 deg/px): ~0.30 m/px north-south but only
  ~0.26 m/px east-west at 30N, so pixels are NOT square in metres; SatMap.crop() resamples to square metres.
- Region 07 has no pose columns (heading = None). Region 09's map is split in 4 tifs (SatMap can't open it).
  Regions 05/11 have height ~2000-2500 m, which looks like height above sea level, so the height-based GSD
  estimate is doubtful there (also 07/10: images are only 3000 px wide).
"""
import glob
import os

import cv2
import numpy as np
import pandas as pd
import tifffile
import zarr

from nadir.geo import meters_per_deg

COLS = dict(filename="filename", lat="lat", lon="lon", alt="height", heading="Phi1")


def regions(root):
    return sorted(d for d in os.listdir(root) if d.isdigit() and os.path.isdir(os.path.join(root, d)))


def load_region(root, region):
    df = pd.read_csv(os.path.join(root, region, f"{region}.csv"))
    df.columns = [c.strip() for c in df.columns]
    missing = [c for k, c in COLS.items() if k != "heading" and c not in df.columns]
    if missing:
        raise SystemExit(f"region {region}: columns {missing} missing (have {list(df.columns)})")
    return df


def map_bounds(root, region):
    """(lat_min, lat_max, lon_min, lon_max) from satellite_coordinates_range.csv (LT = top-left, RB = bottom-right)."""
    # the released UAV-VisLoc zip names it "satellite_ coordinates_range.csv", with a space
    t = pd.read_csv(glob.glob(os.path.join(root, "satellite_*coordinates_range.csv"))[0])
    r = t[t.mapname == f"satellite{region}.tif"]
    if r.empty:
        raise SystemExit(f"satellite{region}.tif not listed in satellite_coordinates_range.csv")
    r = r.iloc[0]
    return float(r.RB_lat_map), float(r.LT_lat_map), float(r.LT_lon_map), float(r.RB_lon_map)


class SatMap:
    """Windowed reader for one satellite tif (never loads the whole map)."""

    def __init__(self, root, region):
        path = os.path.join(root, region, f"satellite{region}.tif")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found (region 09 is split into 4 tifs and is not supported)")
        self.z = zarr.open(tifffile.imread(path, aszarr=True), mode="r")
        self.h, self.w = self.z.shape[:2]
        self.lat_min, self.lat_max, self.lon_min, self.lon_max = map_bounds(root, region)

    def crop(self, lat, lon, width_m, height_m, gsd):
        """North-up RGB crop centred on (lat, lon), covering width_m x height_m, resampled to square `gsd` m/px.
        Parts outside the map are black."""
        m_lat, m_lon = meters_per_deg(lat)
        px_per_deg_x = self.w / (self.lon_max - self.lon_min)
        px_per_deg_y = self.h / (self.lat_max - self.lat_min)
        cx = (lon - self.lon_min) * px_per_deg_x
        cy = (self.lat_max - lat) * px_per_deg_y
        hw = width_m / 2 / m_lon * px_per_deg_x
        hh = height_m / 2 / m_lat * px_per_deg_y
        x0, x1, y0, y1 = int(round(cx - hw)), int(round(cx + hw)), int(round(cy - hh)), int(round(cy + hh))
        canvas = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        sx0, sx1, sy0, sy1 = max(x0, 0), min(x1, self.w), max(y0, 0), min(y1, self.h)
        if sx1 > sx0 and sy1 > sy0:
            canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = self.z[sy0:sy1, sx0:sx1]
        return cv2.resize(canvas, (round(width_m / gsd), round(height_m / gsd)), interpolation=cv2.INTER_AREA)
