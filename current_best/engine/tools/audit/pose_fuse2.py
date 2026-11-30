"""Fusion follow-up (audit 19 Nov, pose P2b). Real dumps; spatial-fold CV. Correction applied as a camera-axes rotation of the IMU attitude (tilt only), heading = + WMM declination.
Models: IMU; IMU + w * image tilt (per frame); IMU + w * fold-mean image tilt (the constant part only: diagnosis, cross-frame); mount constant (camera axes, fitted);
mount + w * (image tilt - its training mean) (does the per-frame image tilt add anything once the mount is known?). Image tilt sources: grid PnP, dense full-frame (pose_dense.py)."""
import csv, glob, hashlib, json, math, os, sys
import cv2, numpy as np
sys.path.insert(0, "/home/obliviontrek/Desktop/Ideaforge/final-audit-2026-11-19/local/pydeps")
from pygeomag import GeoMag
GM = GeoMag(coefficients_file="/home/obliviontrek/Desktop/Ideaforge/final-audit-2026-11-19/local/pydeps/pygeomag/wmm/WMM_2025.COF")
D = "/home/obliviontrek/Desktop/newdev_2026-11-18/results/pnpdiag/dump_pnp"
M = {r["filename"].rsplit(".", 1)[0]: r for r in csv.DictReader(open("/home/obliviontrek/Desktop/newdev_2026-11-18/meta/metadata.csv"))}
F = {x["name"]: x for x in json.load(open("pose/fuse.json"))}
DN = {}
for l in open("pose/dense_all.jsonl"):
    d = json.loads(l)
    if "p" in d: DN[d["name"]] = np.array(d["p"][:2])
def fold(m):
    c = (int(float(m["lat_gtruth"]) * 111.32), int(float(m["lon_gtruth"]) * 111.32 * math.cos(math.radians(27.1)))); return int(hashlib.sha256(repr(c).encode()).hexdigest(), 16) % 5
X = []
for name in F:
    if name not in DN: continue
    z = np.load(f"{D}/{name}.npz"); m = M[name]; H = z["H"]; tile = json.loads(str(z["tile"])); th, tw = z["shape"]
    gp = H @ np.r_[z["centre"], 1.0]; gx, gy = gp[0] / gp[2], gp[1] / gp[2]
    dec = GM.calculate(glat=float(m["lat_sc"]), glon=float(m["lon_sc"]), alt=0.2, time=2025.0, allow_date_outside_lifespan=True).d
    X.append(dict(k=fold(m), R=z["R"], h=float(z["h"]), glat=tile["lat_max"] - gy / th * (tile["lat_max"] - tile["lat_min"]), glon=tile["lon_min"] + gx / tw * (tile["lon_max"] - tile["lon_min"]),
                  tl=float(m["lat_gtruth"]), tn=float(m["lon_gtruth"]), s=math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"])), dec=dec,
                  grid=np.array(F[name]["grid"][:2]), dense=DN[name]))
N = len(X); kf = np.array([x["k"] for x in X])
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def P(x, dxy):
    Rz = cv2.Rodrigues(np.array([0, 0, math.radians(x["dec"])]))[0]  # declination: turn about NED down axis
    R = Rz @ x["R"] @ cv2.Rodrigues(np.radians([dxy[0], dxy[1], 0.0]))[0]; r = R[:, 2]; ne = x["h"] * r[:2] / r[2]
    lat = x["glat"] - ne[0] / 111320.0; lon = x["glon"] - ne[1] / (111320.0 * math.cos(math.radians(x["glat"])))
    return pts(math.hypot((lat - x["tl"]) * 111320.0, (lon - x["tn"]) * 111320.0 * math.cos(math.radians(x["tl"]))), x["s"])
W = [round(0.05 * i, 2) for i in range(0, 13)]; C = [(a / 10, b / 10) for a in range(-12, 5) for b in range(-12, 5)]
def cv(fn, params):
    tot = 0; ch = []
    for k in range(5):
        tr = [x for x in X if x["k"] != k]; te = [x for x in X if x["k"] == k]
        best = max(params, key=lambda p: sum(P(x, fn(x, p, tr)) for x in tr)); ch.append(best)
        tot += sum(P(x, fn(x, best, tr)) for x in te)
    return round(tot / (10.0 * N), 4), ch
mean_of = lambda tr, src: np.mean([x[src] for x in tr], 0)
print(f"frames {N}; IMU + declination: {sum(P(x, (0, 0)) for x in X) / (10.0 * N):.4f}")
for src in ("grid", "dense"):
    print(f"[{src}] IMU + w*image tilt (per frame): {cv(lambda x, w, tr: w * x[src], W)}")
    print(f"[{src}] IMU + w*training-mean image tilt (constant only, diagnosis): {cv(lambda x, w, tr: w * mean_of(tr, src), W)}")
print(f"mount constant (camera axes): {cv(lambda x, c, tr: np.array(c), C)}")
for src in ("grid", "dense"):
    PC = [(c, w) for c in C[::2] for w in (0.0, 0.1, 0.2, 0.3)]
    print(f"[{src}] mount + w*(image tilt - training mean): {cv(lambda x, p, tr: np.array(p[0]) + p[1] * (x[src] - mean_of(tr, src)), PC)}")
