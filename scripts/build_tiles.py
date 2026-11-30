"""UAV-VisLoc satellite maps -> overlapping north-up tiles + data/tiles/tiles.json.

Per region of --queries: a grid of square tiles of --size-m metres resampled to --gsd m/px (default 512 m at 1 m/px =
512 x 512 px), neighbours overlapping by --overlap (0.5 = stride 256 m). The last row/column is shifted back so the
grid reaches the map edge. Tiles that are more than half black (outside the map) are dropped.
--gsd must equal the gsd of the query images (benchmark_data/queries.json: 1.0).

  python scripts/build_tiles.py --root data/raw/UAV-VisLoc

IR queries (regions thermal_*): all places share one reference map (data/raw/thermal_uav, 0.3 m/px UTM GeoTIFF), so it is cut once
and every thermal_* region of --queries gets its own tiles.json entries pointing at the same PNGs (retrieve.py only offers a query
the tiles of its own region):
  python scripts/build_tiles.py --queries benchmark_data/queries_ir.json --size-m 1024 --out-dir data/tiles_ir
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from nadir import io as nio
from nadir import thermal, visloc
from nadir.geo import meters_per_deg, offset_latlon


def centres(length_m, size_m, stride_m):
    """Tile centre offsets (m) along one axis; the last tile ends exactly at the map edge."""
    if length_m <= size_m:
        return np.array([length_m / 2])
    return np.unique(np.r_[np.arange(size_m / 2, length_m - size_m / 2, stride_m), length_m - size_m / 2])


def cut(m, region, size_m, overlap, gsd, out_dir, tiles, new_id):
    """Cut map `m` (anything with lat/lon bounds and SatMap.crop) into tiles, adding them to `tiles`."""
    m_lat, m_lon = meters_per_deg((m.lat_min + m.lat_max) / 2)
    width_m, height_m = (m.lon_max - m.lon_min) * m_lon, (m.lat_max - m.lat_min) * m_lat
    stride = size_m * (1 - overlap)
    n = 0
    for dy in centres(height_m, size_m, stride):
        for dx in centres(width_m, size_m, stride):
            lat, lon = offset_latlon(m.lat_max, m.lon_min, dx, -dy)
            img = m.crop(lat, lon, size_m, size_m, gsd)
            if (img.max(2) == 0).mean() > 0.5:
                continue
            tid = new_id()
            path = os.path.join(out_dir, f"{tid}.png")
            cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            la0, lo0 = offset_latlon(lat, lon, -size_m / 2, -size_m / 2)
            la1, lo1 = offset_latlon(lat, lon, size_m / 2, size_m / 2)
            tiles[tid] = dict(image=path, region=region, lat_min=float(la0), lat_max=float(la1),
                              lon_min=float(lo0), lon_max=float(lo1), size_m=size_m)
            n += 1
    return n


def self_test():
    """Synthetic map 3000 x 2000 m: tile count, overlap and bounds."""
    class Fake:
        lat_min, lon_min = 30.0, 114.0
        m_lat, m_lon = meters_per_deg(30.001)
        lat_max, lon_max = 30.0 + 2000 / m_lat, 114.0 + 3000 / m_lon

        def crop(self, lat, lon, w, h, gsd):
            return np.full((round(h / gsd), round(w / gsd), 3), 255 if lon < 114.0 + 2400 / self.m_lon else 0, np.uint8)

    assert list(centres(3000, 1024, 512)) == [512, 1024, 1536, 2048, 2488] and list(centres(800, 1024, 512)) == [400]
    tiles, out = {}, os.path.join("smoke", "tiles_selftest")
    os.makedirs(out, exist_ok=True)
    n = cut(Fake(), "syn", 1024, 0.5, 8.0, out, tiles, nio.id_counter(tiles, "t_", 6))
    assert n == 4 * 3, n  # 5 x 3 grid, last column is all black -> dropped
    t = list(tiles.values())
    m_lat, m_lon = meters_per_deg(t[0]["lat_max"])
    assert abs((t[0]["lon_max"] - t[0]["lon_min"]) * m_lon - 1024) < 1 and abs((t[1]["lon_min"] - t[0]["lon_min"]) * m_lon - 512) < 1
    assert abs(t[0]["lat_max"] - Fake.lat_max) * m_lat < 1 and abs(t[0]["lon_min"] - Fake.lon_min) * m_lon < 1
    print("build_tiles self-test OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/UAV-VisLoc")
    ap.add_argument("--thermal-root", default="data/raw/thermal_uav", help="for regions named thermal_*")
    ap.add_argument("--queries", default="benchmark_data/queries.json", help="tiles are cut for the regions in here")
    ap.add_argument("--size-m", type=float, default=512)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--gsd", type=float, default=1.0)
    ap.add_argument("--out-dir", default="data/tiles")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing tiles.json that holds tiles of a different --size-m")
    args = ap.parse_args()
    if args.self_test:
        return self_test()

    tj = os.path.join(args.out_dir, "tiles.json")
    if os.path.exists(tj) and not args.force:  # tile ids restart at t_000001, so a different size would silently replace the tiles that saved runs point to
        old = {v.get("size_m") for v in nio.load_json(tj).values()}
        if old != {args.size_m}:
            sys.exit(f"{tj} holds tiles of size_m {sorted(old, key=str)}; building {args.size_m:g} m tiles here would overwrite them under the same ids.\n"
                     f"  use --out-dir data/tiles_{args.size_m:g} (and retrieve.py --tiles data/tiles_{args.size_m:g}/tiles.json --tag t{args.size_m:g}) or --force")
    os.makedirs(args.out_dir, exist_ok=True)
    tiles = {}
    new_id = nio.id_counter(tiles, "t_", 6)
    thermal_first = None  # (region, ids) of the first thermal_* region: the others reuse its PNGs
    for r in sorted({v["region"] for v in nio.load_queries(args.queries).values()}):
        if r.startswith("thermal_") and thermal_first:
            for tid in thermal_first[1]:
                tiles[new_id()] = dict(tiles[tid], region=r)
            n = len(thermal_first[1])
        elif r.startswith("thermal_"):
            before = set(tiles)
            n = cut(thermal.ThermalMap(args.thermal_root), r, args.size_m, args.overlap, args.gsd, args.out_dir, tiles, new_id)
            thermal_first = (r, [t for t in tiles if t not in before])
        else:
            n = cut(visloc.SatMap(args.root, r), r, args.size_m, args.overlap, args.gsd, args.out_dir, tiles, new_id)
        print(f"region {r}: {n} tiles", flush=True)
    nio.save_json(tiles, os.path.join(args.out_dir, "tiles.json"))
    print(f"wrote {len(tiles)} tiles to {args.out_dir}/tiles.json")


if __name__ == "__main__":
    main()
