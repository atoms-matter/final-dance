"""A fake big map for timing preprocessing: a VRT (a few kB) that repeats one real map edge to edge until it covers km x km, on the
source's own pixel grid, CRS and bands. Content repeats, so it is for timing and disk use only, never for scores.
  python tools/fake_big_map.py SRC.tif OUT.vrt --km 100"""
import argparse
import math

import rasterio

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--km", type=float, default=100.0)
a = ap.parse_args()
with rasterio.open(a.src) as s:
    w, h, res, t, n = s.width, s.height, s.res[0], s.transform, s.count
    dt = {"uint16": "UInt16", "uint8": "Byte", "int16": "Int16", "float32": "Float32"}[s.dtypes[0]]
    W = H = int(math.ceil(a.km * 1000 / res))
    crs = s.crs.to_wkt()
    nod = s.nodata
tiles = [(r, c) for r in range(0, H, h) for c in range(0, W, w)]
with open(a.out, "w") as f:
    f.write(f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}">\n<SRS>{crs}</SRS>\n')
    f.write(f"<GeoTransform>{t.c}, {t.a}, 0, {t.f}, 0, {t.e}</GeoTransform>\n")
    for bnd in range(1, n + 1):
        f.write(f'<VRTRasterBand dataType="{dt}" band="{bnd}">\n' + (f"<NoDataValue>{nod}</NoDataValue>\n" if nod is not None else ""))
        for r, c in tiles:
            f.write(f'<SimpleSource><SourceFilename relativeToVRT="0">{a.src}</SourceFilename><SourceBand>{bnd}</SourceBand>'
                    f'<SrcRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/><DstRect xOff="{c}" yOff="{r}" xSize="{w}" ySize="{h}"/></SimpleSource>\n')
        f.write("</VRTRasterBand>\n")
    f.write("</VRTDataset>\n")
print(f"{a.out}: {W} x {H} px ({a.km:g} km at {res:g} m), {len(tiles)} copies of {w} x {h}, {n} band(s)")
