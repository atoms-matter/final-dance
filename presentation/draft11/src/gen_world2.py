"""Adds to js/world-data.js (writes js/world-data2.js): the photo's 81,920 pixels with their ground positions,
the real DINOv2 similarity surface and colours (gen_dino.py), map layers and the 500 dev2 photo positions."""
import sys, io, json, csv, base64, glob
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from osgeo import gdal, osr
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
ELEV = LinearSegmentedColormap.from_list("e", ["#0b1a12", "#3c5f2c", "#8CC63F", "#f0f6e4"])
gdal.UseExceptions(); DEV2, DUMP, DINO, OUT = sys.argv[1:5]
ll, u = osr.SpatialReference(), osr.SpatialReference(); ll.ImportFromEPSG(4326); u.ImportFromEPSG(32642)
for s in (ll, u): s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
fw = osr.CoordinateTransformation(ll, u); rows = list(csv.DictReader(open(f"{DEV2}/metadata.csv"))); r = [x for x in rows if "7332d21a" in x["filename"]][0]
tx, ty, _ = fw.TransformPoint(float(r["lon_gtruth"]), float(r["lat_gtruth"])); f = lambda k: float(r[k]); z = np.load(DUMP, allow_pickle=True)
def uri(im, fmt="JPEG", **k): b = io.BytesIO(); im.save(b, fmt, **k); return f"data:image/{fmt.lower()};base64," + base64.b64encode(b.getvalue()).decode()
b64 = lambda a: base64.b64encode(a.tobytes()).decode(); W = {}
# pixels: raw -> undistorted ray -> canvas (north up) -> map, by the fitted homography
raw = np.array(Image.open(f"{DEV2}/images/{r['filename']}")).astype(float); assert raw.shape == (256, 320), raw.shape
lo, hi = np.percentile(raw, [1, 99]); col = (colormaps["inferno"](np.clip((raw - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
K = np.array([[f("cam_fx"), 0, f("cam_cx")], [0, f("cam_fy"), f("cam_cy")], [0, 0, 1]]); dist = np.array([f("cam_k1"), f("cam_k2"), f("cam_p1"), f("cam_p2"), f("cam_k3")])
yy, xx = np.mgrid[0:256, 0:320]; x0, y0 = ((xx - K[0, 2]) / K[0, 0]).ravel(), ((yy - K[1, 2]) / K[1, 1]).ravel(); x, y = x0.copy(), y0.copy(); k1, k2, p1, p2, k3 = dist
for _ in range(30):  # inverse of the OpenCV lens model
    r2 = x * x + y * y; rad = np.maximum(1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3, .4); x, y = (x0 - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / rad, (y0 - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / rad
p = np.c_[x, y]
d = np.c_[p, np.ones(len(p))] @ z["R"].T; h = float(z["h"]); n, e = h * d[:, 0] / d[:, 2], h * d[:, 1] / d[:, 2]; m = json.loads(str(z["meta"])); g = m["gsd_m"]
c = np.c_[(e - m["east_at_left_edge_m"]) / g, (m["north_at_top_edge_m"] - n) / g, np.ones(len(e))] @ z["H"].T; c = c[:, :2] / c[:, 2:]; t = json.loads(str(z["tile"])); ch, cw = z["crop"].shape
lon = t["lon_min"] + (c[:, 0] + .5) / cw * (t["lon_max"] - t["lon_min"]); lat = t["lat_max"] - (c[:, 1] + .5) / ch * (t["lat_max"] - t["lat_min"]); a = np.array(fw.TransformPoints(np.c_[lon, lat].tolist()))
gr = np.c_[a[:, 0] - tx, a[:, 1] - ty].astype(np.float32); print("pixel ground range", gr.min(0), gr.max(0)); ref = json.loads(open(OUT.replace("world-data2", "world-data")).read()[13:-1])
mid = gr.reshape(256, 320, 2)[122, 163]; print("principal pixel", mid, "expected G", ref["G"])
W["pix"] = {"col": b64(col), "ground": b64(gr)}
# matched points as ground positions
def c2u(u_, v_): q = fw.TransformPoint(t["lon_min"] + (u_ + .5) / cw * (t["lon_max"] - t["lon_min"]), t["lat_max"] - (v_ + .5) / ch * (t["lat_max"] - t["lat_min"])); return [round(q[0] - tx, 1), round(q[1] - ty, 1)]
P = z["inlier_pts"]; W["inl"] = [c2u(*P[k][2:]) for k in range(0, len(P), 3)]
# similarity surface
o = np.load(DINO); s = o["s"]; zn = (s - s.mean()) / s.std(); hh, ww = o["hw"]; idx = np.unravel_index(s.argmax(), s.shape)
cen = lambda i, k: ((i + k / 2) * 14 + 70 - 4000) * .5; print("peak at east %.1f north %.1f m, z %.2f" % (cen(idx[1], ww), -cen(idx[0], hh), zn.max()))
W["sim"] = {"n": s.shape[0], "x0": cen(0, ww), "x1": cen(s.shape[1] - 1, ww), "z0": cen(0, hh), "z1": cen(s.shape[0] - 1, hh), "uri": uri(Image.fromarray((np.clip(zn / zn.max(), 0, 1) * 255).astype(np.uint8)), "PNG")}
tok = (np.moveaxis(o["gcol"], 0, -1) * 255).astype(np.uint8); W["tok"] = uri(Image.fromarray(tok).resize((1104, 1104), Image.BILINEAR), quality=86)
# the same stretch of ground in DINOv2 colours: map crop and photo
i, j = idx; sub = tok[i:i + hh, j:j + ww].copy(); ph = (np.moveaxis(o["fcol"], 0, -1) * 255).astype(np.uint8); vm = o["vm"]
W["tokMap"] = uri(Image.fromarray(np.dstack([sub, vm * 255]).astype(np.uint8)), "PNG"); W["tokPhoto"] = uri(Image.fromarray(np.dstack([ph, vm * 255]).astype(np.uint8)), "PNG")
ds = gdal.Open(f"{DEV2}/ref.tif"); mp = lambda half, n, cx=tx, cy=ty: gdal.Warp("", ds, format="MEM", outputBounds=(cx - half, cy - half, cx + half, cy + half), width=n, height=n, resampleAlg="average").ReadAsArray()
M = mp(2000, 1024); B = nd.gaussian_filter(M.astype(np.float32), 1); ed = np.hypot(nd.sobel(B, 0), nd.sobel(B, 1)); ed[nd.binary_dilation(M == 0, iterations=5)] = 0
W["edge"] = uri(Image.fromarray((np.clip(ed / np.percentile(ed, 98.5), 0, 1) * 255).astype(np.uint8)), quality=85)
dm = gdal.Warp("", f"{DEV2}/dem.tif", format="MEM", dstSRS="EPSG:32642", outputBounds=(tx - 2000, ty - 2000, tx + 2000, ty + 2000), width=512, height=512, resampleAlg="cubicspline").ReadAsArray(); lo, hi = np.percentile(dm, [1, 99]); W["elev"] = uri(Image.fromarray((ELEV(np.clip((dm - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)), quality=90)
F = mp(14000, 2048, tx, ty); v = F > 0; lo, hi = np.percentile(F[v], [1, 99.5]); fn = np.clip((F - lo) / (hi - lo), 0, 1); fn[v & (fn < .08)] = .08; fn[~v] = 0; W["far"] = {"half": 14000, "uri": uri(Image.fromarray((fn * 255).astype(np.uint8)), quality=86)}
W["fl"] = [[round(x - tx), round(y - ty), round(float(q_["alt"]))] for q_ in rows for x, y, _ in [fw.TransformPoint(float(q_["lon_gtruth"]), float(q_["lat_gtruth"]))]]
open(OUT, "w").write("Object.assign(window.WORLD," + json.dumps(W) + ");"); print("MB", len(json.dumps(W)) / 1e6, "flights", len(W["fl"]), np.array(W["fl"]).min(0), np.array(W["fl"]).max(0))
Image.fromarray(tok).save(sys.argv[5] + "/tok.png"); Image.fromarray(sub).resize((480, 480), 0).save(sys.argv[5] + "/a.png"); Image.fromarray(ph).resize((480, 480), 0).save(sys.argv[5] + "/b.png"); Image.fromarray((np.clip(zn / zn.max(), 0, 1) * 255).astype(np.uint8)).resize((480, 480)).save(sys.argv[5] + "/s.png"); Image.fromarray((fn * 255).astype(np.uint8)).resize((480, 480)).save(sys.argv[5] + "/f.png")
