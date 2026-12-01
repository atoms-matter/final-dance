"""Cut one real scene into N overlapping row bands laid out like an NRSC delivery (<out>/<name>_<k>/BAND.tif, uint16, 256 px tiles, no
compression, nodata 0), for a multi-file dry run whose mosaic must give back the original pixels exactly.
  python tools/split_scene.py SRC.tif OUT_DIR --n 3 --overlap 2000"""
import argparse
from pathlib import Path

import rasterio
from rasterio.windows import Window

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--overlap", type=int, default=2000, help="rows shared by neighbouring bands")
a = ap.parse_args()
with rasterio.open(a.src) as s:
    step = s.height // a.n
    for k in range(a.n):
        r0, r1 = max(0, k * step - a.overlap // 2), s.height if k == a.n - 1 else min(s.height, (k + 1) * step + a.overlap // 2)
        win = Window(0, r0, s.width, r1 - r0)
        prof = dict(s.profile, height=r1 - r0, transform=s.window_transform(win), tiled=True, blockxsize=256, blockysize=256, compress=None,
                    BIGTIFF="IF_SAFER", nodata=0)
        d = Path(a.out) / f"{Path(a.src).parent.name}_{k}"
        d.mkdir(parents=True, exist_ok=True)
        with rasterio.open(d / "BAND.tif", "w", **prof) as o:
            for r in range(0, r1 - r0, 4096):
                w = Window(0, r, s.width, min(4096, r1 - r0 - r))
                o.write(s.read(window=Window(0, r0 + r, s.width, w.height)), window=w)
        print(f"{d}/BAND.tif rows {r0}-{r1}")
