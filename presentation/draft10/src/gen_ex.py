"""Everything the deck shows about the one example photo -> js/ex-data.js"""
import sys, json, io, base64, csv, numpy as np
from PIL import Image
from scipy import ndimage as nd
from matplotlib import colormaps
DEV2, DUMP, EX, DINO, OUT, ASSETS = sys.argv[1:7]
def uri(a, fmt="PNG", **k): b = io.BytesIO(); Image.fromarray(a.astype(np.uint8)).save(b, fmt, **k); return f"data:image/{fmt.lower()};base64," + base64.b64encode(b.getvalue()).decode()
z = np.load(DUMP, allow_pickle=True); r = [x for x in csv.DictReader(open(f"{DEV2}/metadata.csv")) if "7332d21a" in x["filename"]][0]; f = lambda k: float(r[k]); X = {}
raw = np.array(Image.open(f"{DEV2}/images/{r['filename']}")).astype(float); lo, hi = np.percentile(raw, [1, 99]); print("raw", raw.min(), raw.max(), lo, hi)
X["flat"] = uri(np.clip(raw / 65535 * 255, 0, 255)); X["str"] = uri(colormaps["inferno"](np.clip((raw - lo) / (hi - lo), 0, 1))[..., :3] * 255)
# warp mesh: 41 x 33 vertices through each step
K = [f("cam_fx"), f("cam_fy"), f("cam_cx"), f("cam_cy")]; k1, k2, k3, p1, p2 = [f("cam_" + k) for k in ("k1", "k2", "k3", "p1", "p2")]
vx, vy = np.meshgrid(np.linspace(0, 319, 41), np.linspace(0, 255, 33)); x0, y0 = (vx - K[2]) / K[0], (vy - K[3]) / K[1]; x, y = x0.copy(), y0.copy()
for _ in range(30): r2 = x * x + y * y; rad = np.maximum(1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3, .4); x, y = (x0 - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / rad, (y0 - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / rad
h = float(z["h"]); d = np.stack([x, y, np.ones_like(x)], -1) @ z["R"].T; north, east = h * d[..., 0] / d[..., 2], h * d[..., 1] / d[..., 2]; m = json.loads(str(z["meta"])); g = m["gsd_m"]
R = z["R"]; ang = np.arctan2(-R[1, 1], -R[0, 1]); ca, sa = np.cos(ang), np.sin(ang); right, down = -(north * sa - east * ca), -(north * ca + east * sa); print("image-up heading", np.degrees(ang))
world = np.load(EX + "/pix.npz")["gr"]; W = world.reshape(256, 320, 2); gi = np.round(vy).astype(int), np.round(vx).astype(int)
rd = lambda a: np.round(a, 2).ravel().tolist()
X["mesh"] = {"raw": [rd(x0 * h), rd(y0 * h)], "und": [rd(x * h), rd(y * h)], "lev": [rd(right), rd(down)], "ang": float(ang), "map": [rd(W[..., 0][gi]), rd(-W[..., 1][gi])]}
# four windows
mt = json.load(open(EX + "/match.json")); X["win"] = [{"x": w["x"], "y": w["y"], "p": np.round(np.c_[w["p0"], w["p1"], w["in"]]).astype(int).tolist(), "H": w["H"]} for w in mt]
ht = np.load(EX + "/heat.npz"); X["heat"] = [{"p0": a.tolist(), "p1": b.tolist(), "u": uri((lambda n: np.dstack([n * 0 + 140, n * 0 + 198, n * 0 + 63, np.clip(n, 0, 1) ** .35 * 255]))(e / e.max()))} for a, b, e in zip(ht["p0"], ht["p1"], ht["h"])]
# CFOG tiles: photo and the map under it, at 2 m per pixel
def cfog(a):
    gx, gy = nd.sobel(a, 1), nd.sobel(a, 0); return np.stack([nd.gaussian_filter(np.abs(gx * np.cos(t) + gy * np.sin(t)), 1.2) for t in np.deg2rad(np.arange(0, 180, 20))])
din = np.load(DINO + "/in.npz"); q, v = din["q"].astype(np.float32), din["valid"]; c0 = (np.array(q.shape) // 2); H = 100; qc = q[c0[0] - H:c0[0] + H, c0[1] - H:c0[1] + H]; cy, cx = int(4000 - 13 / .5), int(4000 - 4 / .5); mc = din["map"][cy - H:cy + H, cx - H:cx + H].astype(np.float32)
fq, fm = cfog(nd.gaussian_filter(q, 1.5)), cfog(nd.gaussian_filter(din["map"][cy - 2 * H:cy + 2 * H, cx - 2 * H:cx + 2 * H].astype(np.float32), 1.5)); fq = fq[:, c0[0] - H:c0[0] + H, c0[1] - H:c0[1] + H]; fm = fm[:, H:3 * H, H:3 * H]
def lime(a): n = np.clip(a / np.percentile(a, 98), 0, 1); return np.dstack([7 + n * 140, 9 + n * 205, 10 + n * 60])
lo2, hi2 = np.percentile(qc, [1, 99]); X["cf"] = {"p": uri(colormaps["inferno"](np.clip((qc - lo2) / (hi2 - lo2), 0, 1))[..., :3] * 255), "m": uri(mc), "pe": [uri(lime(fq[i])) for i in range(9)], "me": [uri(lime(fm[i])) for i in range(9)]}
X["cpk"] = np.load(EX + "/cfog.npz")["pk"].tolist()
for i in range(4):  # Thermal-UAV tiles back to grey: they are plain LWIR
    a = np.array(Image.open(f"{ASSETS}/tuav_{i}.png").convert("RGB")).astype(int); lut = (colormaps["inferno"](np.arange(256))[:, :3] * 255).astype(int); Image.fromarray(((a[:, :, None] - lut) ** 2).sum(-1).argmin(-1).astype(np.uint8)).save(f"{ASSETS}/tuavg_{i}.png")
open(OUT, "w").write("window.EX=" + json.dumps(X) + ";"); print(len(json.dumps(X)) / 1e6, "MB")
