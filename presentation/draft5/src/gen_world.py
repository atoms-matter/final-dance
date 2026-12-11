"""Exports the real dev2 map, GLO-30 terrain, thermal frame and logged peaks for the deck's
3D world (js/world-data.js, textures inlined so it works from file://).
Needs: numpy, Pillow, GDAL, matplotlib and the dev2 copy + matcher dump (paths in argv)."""
import sys, io, json, glob, math, csv, base64
import numpy as np
from PIL import Image
from osgeo import gdal, osr
from matplotlib import colormaps
gdal.UseExceptions()
DEV2, DUMP, COARSE, OUT = sys.argv[1:5]
d = gdal.Open(f"{DEV2}/ref.tif"); gt = d.GetGeoTransform(); band = d.GetRasterBand(1)
dem = gdal.Open(f"{DEV2}/dem.tif"); dg = dem.GetGeoTransform()
ll, utm = osr.SpatialReference(), osr.SpatialReference()
ll.ImportFromEPSG(4326); utm.ImportFromEPSG(32642)
for s in (ll, utm): s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
fw, bw = osr.CoordinateTransformation(ll, utm), osr.CoordinateTransformation(utm, ll)
row = [r for r in csv.DictReader(open(f"{DEV2}/metadata.csv")) if "7332d21a" in r["filename"]][0]
tx, ty, _ = fw.TransformPoint(float(row["lon_gtruth"]), float(row["lat_gtruth"]))

def crop(cx, cy, half, n):
    """n x n px, 2*half m wide, north up; 0 outside the map."""
    r = gdal.Warp("", d, format="MEM", outputBounds=(cx-half, cy-half, cx+half, cy+half), width=n, height=n, resampleAlg="average" if 2*half/n > .5 else "cubic", dstNodata=0)
    return r.ReadAsArray().astype(float)
def terrain(cx, cy, half, n):
    r = gdal.Warp("", dem, format="MEM", dstSRS="EPSG:32642", outputBounds=(cx-half, cy-half, cx+half, cy+half), width=n, height=n, resampleAlg="cubicspline")
    return r.ReadAsArray().astype(float)
def uri(im, fmt="JPEG", **k):
    b = io.BytesIO(); im.save(b, fmt, **k); return f"data:image/{fmt.lower()};base64," + base64.b64encode(b.getvalue()).decode()
def tone(a):
    m = a > 0; lo, hi = np.percentile(a[m], [1, 99.5]); n = np.clip((a-lo)/(hi-lo), 0, 1); n[~m] = 0.06
    return Image.fromarray((n*255).astype(np.uint8))
res = {}
for name, half, n in (("wide", 7000, 2048), ("mid", 2000, 2048), ("near", 520, 2048)):
    a = crop(tx, ty, half, n); print(name, "outside map %.2f" % (a == 0).mean()); res[name] = {"half": half, "uri": uri(tone(a), quality=86)}
H = 7000; N = 141; T = terrain(tx, ty, H, N); base = float(terrain(tx, ty, 60, 3)[1, 1])
res["dem"] = {"half": H, "n": N, "z": [round(float(v)-base, 1) for v in T.ravel()]}
# thermal frame placed by its fitted homography
z = np.load(DUMP, allow_pickle=True); tile = json.loads(str(z["tile"])); ch, cw = z["crop"].shape
def crop_to_utm(u, v):
    lon = tile["lon_min"] + (u+.5)/cw*(tile["lon_max"]-tile["lon_min"]); lat = tile["lat_max"] - (v+.5)/ch*(tile["lat_max"]-tile["lat_min"])
    x, y, _ = fw.TransformPoint(lon, lat); return x-tx, y-ty
def q_to_utm(x, y):
    p = z["H"] @ [x, y, 1]; return crop_to_utm(p[0]/p[2], p[1]/p[2])
q, valid = z["q"].astype(float), z["valid"]; lo, hi = np.percentile(q[valid], [1, 99])
rgba = (colormaps["inferno"](np.clip((q-lo)/(hi-lo), 0, 1))*255).astype(np.uint8); rgba[..., 3] = valid*255
qh, qw = q.shape; K = 16
res["thermal"] = {"uri": uri(Image.fromarray(rgba).resize((qw*2, qh*2), Image.LANCZOS), "PNG"), "k": K,
  "grid": [[round(c, 2) for c in q_to_utm(i/K*qw, j/K*qh)] for j in range(K+1) for i in range(K+1)]}
G = q_to_utm(*z["centre"]); print("G err %.2f m" % math.hypot(*G), G)
# IMU offset: R rows world<-cam ; ray of the image centre used by the canvas
print("axis_ne", z["axis_ne"], "G+axis?", math.hypot(G[0]-z["axis_ne"][1], G[1]-z["axis_ne"][0]), math.hypot(G[0]+z["axis_ne"][1], G[1]+z["axis_ne"][0]))
res["G"] = G
co = json.load(open(COARSE)); res["peaks"] = [[round(x-tx, 1), round(y-ty, 1)] for x, y in co["sweep"]]; res["looks"] = [[round(x-tx, 1), round(y-ty, 1)] for x, y in co["q1"]]
# matcher inliers for the match scene: canvas px -> crop px
Pts = z["inlier_pts"]; cells = {}
for k, (x, y, u, v) in enumerate(Pts): cells.setdefault((int(x/qw*9), int(y/qh*9)), k)
res["match"] = {"pts": [[round(float(c), 1) for c in Pts[k]] for k in cells.values()], "qw": qw, "qh": qh, "cw": cw, "ch": ch, "H": z["H"].ravel().tolist(), "c": z["centre"].tolist(),
  "crop": uri(tone(z["crop"].astype(float)), quality=90), "hull": None}
from scipy.spatial import ConvexHull
ys, xs = np.nonzero(valid); p = np.c_[xs, ys]; h = p[ConvexHull(p).vertices]; res["match"]["hull"] = h[:: max(1, len(h)//60)].tolist()
# 58 m square around the truth, as in the report's Fig. 19
res["zoom"] = {"uri": uri(tone(crop(tx, ty, 29, 900)), quality=90), "half": 29}
# elevation profile W-E through the truth
open(OUT, "w").write("window.WORLD=" + json.dumps(res) + ";")
print("base elev", base, "dem rel", min(res["dem"]["z"]), max(res["dem"]["z"]), "MB", len(json.dumps(res))/1e6)
