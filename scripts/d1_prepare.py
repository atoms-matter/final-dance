"""Organiser dev data d1 -> engine inputs (nadir/d1.py). Nothing is written next to the original data.

  python scripts/d1_prepare.py reference --src SAT.tif --out DIR [--gsd 0.5]
      DIR/reference_map/d1/ref.tif (8-bit RGB working copy, windowed), DIR/tiles/ (256 m, 50 % overlap, 1 m/px) and DIR/index/ (MegaLoc + VLAD fitted on those tiles), as scripts/build_ir_index.py.
      Run the engine with NADIR_UTM_LON0=75 (UTM zone 43N) and --config {"map_name": "d1"}.
  python scripts/d1_prepare.py queries --d1 DIR_WITH_metadata.csv_AND_PNGs --out DIR [--prior none|sim --src SAT.tif --seed 0 --max-m 5000] [--limit N]
      DIR/queries.json (truth-free), images/ (undistorted raw16), gt.json + meta.json (scoring only). prior sim = GT + a random offset up to --max-m, clipped to the map extent.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("NADIR_UTM_LON0", "75")  # before nadir.thermal is imported
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from nadir import d1


def reference(a):
    import build_ir_index as bi
    import build_tiles as bt
    from nadir import io as nio
    from nadir import thermal
    from nadir.determinism import set_deterministic
    out = Path(a.out)
    (out / "reference_map" / "d1").mkdir(parents=True, exist_ok=True)
    ref = out / "reference_map" / "d1" / "ref.tif"
    if not ref.exists():
        print("reference copy:", d1.build_rgb_reference(a.src, ref, a.gsd))
    m = thermal.ThermalMap(str(out), "d1")
    (out / "tiles").mkdir(exist_ok=True)
    tiles = {}
    n = bt.cut(m, "d1", a.tile_m, 0.5, 1.0, str(out / "tiles"), tiles, nio.id_counter(tiles, "t", 5))
    print(n, "tiles")
    nio.save_json(tiles, out / "tiles" / "tiles.json")
    set_deterministic()
    tid = list(tiles)
    ns = argparse.Namespace(root=str(out), map_name="d1", batch=32)
    bi.build(ns, out, tiles, tid, [tiles[t]["image"] for t in tid])


def queries(a):
    prior = None
    if a.prior == "sim":
        import rasterio
        from pyproj import Transformer
        with rasterio.open(a.src) as s:
            b, crs = s.bounds, s.crs
        fw, bw = Transformer.from_crs(4326, crs, always_xy=True), Transformer.from_crs(crs, 4326, always_xy=True)
        rng = np.random.default_rng(a.seed)
        df = d1.read_metadata(Path(a.d1) / "metadata.csv")
        prior = {Path(r.filename).stem: d1.simulate_prior(r.lat_gtruth, r.lon_gtruth, rng, a.max_m, fw.transform, bw.transform, (b.left, b.bottom, b.right, b.top)) for r in df.itertuples()}
    rows = d1.build_queries(a.d1, a.out, prior, limit=a.limit)
    print(len(rows), "rows ->", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--src", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--gsd", type=float, default=0.5)
    r.add_argument("--tile-m", type=int, default=256)
    q = sub.add_parser("queries")
    q.add_argument("--d1", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--prior", choices=("none", "sim"), default="none")
    q.add_argument("--src")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--max-m", type=float, default=5000.0)
    q.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"reference": reference, "queries": queries}[a.cmd](a)


if __name__ == "__main__":
    main()
