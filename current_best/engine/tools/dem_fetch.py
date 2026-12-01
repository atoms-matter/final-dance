"""Download the Copernicus GLO-30 tiles that cover a map (+ 20 km) into a models/dem folder. Run BEFORE the freeze, on a machine with network
access: preprocessing and serving never download (end-term rules). Writes SOURCES.json (url, sha256, licence, datum) next to the tiles; declare
the DEM in the submission's data list with that attribution.

python tools/dem_fetch.py --map /path/to/released/map --out /path/to/models/dem          # map: a GeoTIFF, a VRT or a folder of them
python tools/dem_fetch.py --bbox 71.2 26.8 71.8 27.3 --out ...                           # or explicit west south east north (degrees)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nadirx import dem as DM  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--map", help="released map GeoTIFF / VRT / folder")
ap.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"))
ap.add_argument("--out", required=True)
ap.add_argument("--margin-m", type=float, default=DM.MARGIN_M)
ap.add_argument("--product", default="glo30", choices=sorted(DM.PRODUCTS))
a = ap.parse_args()
assert bool(a.map) != bool(a.bbox), "give --map or --bbox"
b = DM.map_bounds_ll(a.map, a.margin_m) if a.map else DM.widen(tuple(a.bbox), a.margin_m)
print(f"bounds with margin: {tuple(round(x, 4) for x in b)}; tiles: {[DM.tile_name(*t, a.product) for t in DM.tiles_for(b)]}")
src = DM.fetch(b, a.out, a.product)
print(f"{len(src['tiles'])} tile(s) in {a.out}, missing {src['missing'] or 'none'}")
