"""Fuse the per-frame image tilt with the IMU attitude (audit 19 Nov, pose P2). Replay on the 18 Nov dumps (the answers are recomputed exactly from the dumped H, rectifier and tile).
Model: Gaussian IMU prior (sd s_imu) and an image tilt measurement (sd s_img) -> MAP tilt = IMU + w (image - IMU), w = s_imu^2 / (s_imu^2 + s_img^2). Only the TILT (camera x / y axes) is fused;
heading stays from the compass (+ declination elsewhere). w is chosen on 4 spatial folds by points and applied to the 5th (no truth in the choice for the scored fold).
Variants: image pose from (a) the dumped grid inliers, (b) the smooth RANSAC H. Also reports how well the image tilt predicts the truth-implied pointing correction (regression slope, r)."""
import csv, glob, hashlib, json, math, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from pose_quant_sim import to_original, pnp
D = "/home/obliviontrek/Desktop/newdev_2026-11-18/results/pnpdiag/dump_pnp"
M = {r["filename"].rsplit(".", 1)[0]: r for r in csv.DictReader(open("/home/obliviontrek/Desktop/newdev_2026-11-18/meta/metadata.csv"))}
def fold(m):
    c = (int(float(m["lat_gtruth"]) * 111.32), int(float(m["lon_gtruth"]) * 111.32 * math.cos(math.radians(27.1)))); return int(hashlib.sha256(repr(c).encode()).hexdigest(), 16) % 5
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def rotc(dx, dy):  # camera-axes rotation
    return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]
X = []
for p in sorted(glob.glob(f"{D}/*.npz")):
    z = np.load(p); P = z["inlier_pts"]; name = os.path.basename(p)[:-4]; m = M[name]
    if len(P) < 30: continue
    K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); th, tw = z["shape"]; H = z["H"]; tile = json.loads(str(z["tile"]))
    gp = H @ np.r_[z["centre"], 1.0]; gx, gy = gp[0] / gp[2], gp[1] / gp[2]
    glat = tile["lat_max"] - gy / th * (tile["lat_max"] - tile["lat_min"]); glon = tile["lon_min"] + gx / tw * (tile["lon_max"] - tile["lon_min"])
    tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"]); s = math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"]))
    q = P[:, :2]; img = to_original(q, meta, K, R, h)
    est = {}
    for var, mm in (("grid", P[:, 2:]), ("smooth", cv2.perspectiveTransform(q.reshape(-1, 1, 2), H).reshape(-1, 2))):
        obj = np.c_[(th / 2 - mm[:, 1]) * g, (mm[:, 0] - tw / 2) * g, np.zeros(len(q))]
        b = pnp(obj, img, K)
        if b: est[var] = np.degrees(cv2.Rodrigues(R.T @ b[1].T)[0].ravel())
    if len(est) < 2: continue
    X.append(dict(name=name, k=fold(m), h=h, R=R, glat=glat, glon=glon, tl=tl, tn=tn, s=s, est=est))
def answer(x, dxy):
    r = (x["R"] @ rotc(*dxy))[:, 2]; ne = x["h"] * r[:2] / r[2]
    lat = x["glat"] - ne[0] / 111320.0; lon = x["glon"] - ne[1] / (111320.0 * math.cos(math.radians(x["glat"])))
    return math.hypot((lat - x["tl"]) * 111320.0, (lon - x["tn"]) * 111320.0 * math.cos(math.radians(x["tl"])))
def total(S, var, w, centre=None):
    return sum(pts(answer(x, w * (x["est"][var][:2] - (centre if centre is not None else 0))), x["s"]) for x in S)
W = [round(0.05 * i, 2) for i in range(0, 21)]
print(f"frames {len(X)}; baseline (IMU only, recomputed ray) acc {total(X, 'grid', 0.0) / (10 * len(X)):.4f}")
# truth-implied pointing correction: grid-search dxy minimizing error (fine), for the regression diagnostic
for x in X:
    best = None
    for dx in np.arange(-3, 3.01, 0.1):
        for dy in np.arange(-3, 3.01, 0.1):
            e = answer(x, (dx, dy))
            if best is None or e < best[0]: best = (e, dx, dy)
    x["dtruth"] = np.array(best[1:])
for var in ("grid", "smooth"):
    I = np.array([x["est"][var][:2] for x in X]); T = np.array([x["dtruth"] for x in X])
    for ax in (0, 1):
        a, b = np.polyfit(I[:, ax], T[:, ax], 1); r = np.corrcoef(I[:, ax], T[:, ax])[0, 1]
        print(f"[{var}] axis {'xy'[ax]}: truth correction = {a:.3f} x image tilt {b:+.3f}; r = {r:.2f}")
    tot, wch = 0, []
    for k in range(5):
        tr = [x for x in X if x["k"] != k]; te = [x for x in X if x["k"] == k]
        w = max(W, key=lambda w: (total(tr, var, w), -w)); wch.append(w); tot += total(te, var, w)
    base = total(X, var, 0.0)
    print(f"[{var}] fused, w chosen per fold {wch}: CV acc {tot / (10 * len(X)):.4f} vs IMU only {base / (10 * len(X)):.4f} ({(tot - base) / (10 * len(X)):+.4f})")
    for w in (0.1, 0.25, 0.5, 1.0):
        print(f"    w={w}: {total(X, var, w) / (10 * len(X)):.4f}")
json.dump([dict(name=x["name"], h=x["h"], k=x["k"], grid=x["est"]["grid"].tolist(), smooth=x["est"]["smooth"].tolist(), dtruth=x["dtruth"].tolist()) for x in X], open(sys.argv[1], "w"))
