"""Is the 'random' attitude error structured? (audit 19 Nov, pose P4). Real data: the 18 Nov dumps (482 answers) + dev2 metadata. Ground truth only measures.
Heading: the image measures the frame's heading error directly: the rotation of the matched homography (rectified query -> north-up map) at the image centre.
Candidates (regressors) for the heading error: WMM declination, compass deviation (sin/cos of yaw, 1st and 2nd harmonic), attitude/image time lag in a banked turn
(heading rate = g tan(roll) / v, so lag -> error ~ tan(roll)), Euler-order / convention at large tilts (~ pitch x roll), plain pitch and roll.
Tilt: the truth-implied pointing correction (camera x / y, from pose_fuse.py) regressed on the same features plus a mount constant.
Each model: fitted on 4 spatial folds, scored on the 5th; held-out R^2 and the replayed points (heading models move the camera-foot offset)."""
import csv, glob, hashlib, json, math, os, sys
import numpy as np
sys.path.insert(0, "/home/obliviontrek/Desktop/Ideaforge/final-audit-2026-11-19/local/pydeps")
from pygeomag import GeoMag
GM = GeoMag(coefficients_file="/home/obliviontrek/Desktop/Ideaforge/final-audit-2026-11-19/local/pydeps/pygeomag/wmm/WMM_2025.COF")
ENG = "/home/obliviontrek/Desktop/Nadir-audit/current_best/engine"; sys.path[:0] = [ENG, f"{ENG}/fine_bs"]
from nadir.ir_engine import homography_similarity
D = "/home/obliviontrek/Desktop/newdev_2026-11-18/results/pnpdiag/dump_pnp"
M = {r["filename"].rsplit(".", 1)[0]: r for r in csv.DictReader(open("/home/obliviontrek/Desktop/newdev_2026-11-18/meta/metadata.csv"))}
F = {x["name"]: x for x in json.load(open("pose/fuse.json"))}
w = lambda a: (a + 180) % 360 - 180
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def fold(m):
    c = (int(float(m["lat_gtruth"]) * 111.32), int(float(m["lon_gtruth"]) * 111.32 * math.cos(math.radians(27.1)))); return int(hashlib.sha256(repr(c).encode()).hexdigest(), 16) % 5
X = []
for p in sorted(glob.glob(f"{D}/*.npz")):
    name = os.path.basename(p)[:-4]
    if name not in F: continue
    z = np.load(p); m = M[name]; H = z["H"]; tile = json.loads(str(z["tile"])); th, tw = z["shape"]; rs = json.loads(str(z["meta"]))["shape"]
    rot = homography_similarity(H, rs[1], rs[0])[1]  # deg, at the query centre
    gp = H @ np.r_[z["centre"], 1.0]; gx, gy = gp[0] / gp[2], gp[1] / gp[2]
    glat = tile["lat_max"] - gy / th * (tile["lat_max"] - tile["lat_min"]); glon = tile["lon_min"] + gx / tw * (tile["lon_max"] - tile["lon_min"])
    yaw, pit, rol = float(m["yaw"]), w(float(m["pitch"])), w(float(m["roll"]))
    dec = GM.calculate(glat=float(m["lat_sc"]), glon=float(m["lon_sc"]), alt=0.2, time=2025.0, allow_date_outside_lifespan=True).d
    X.append(dict(name=name, k=fold(m), h=float(z["h"]), rot=rot, yaw=yaw, pit=pit, rol=rol, dec=dec, ax=np.array(z["axis_ne"]), glat=glat, glon=glon,
                  tl=float(m["lat_gtruth"]), tn=float(m["lon_gtruth"]), s=math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"])), dt=np.array(F[name]["dtruth"])))
print("frames", len(X))
def feats(x, names):
    y = math.radians(x["yaw"]); f = dict(const=1.0, sin1=math.sin(y), cos1=math.cos(y), sin2=math.sin(2 * y), cos2=math.cos(2 * y), tanroll=math.tan(math.radians(x["rol"])),
                                           pr=x["pit"] * x["rol"] / 100.0, pitch=x["pit"], roll=x["rol"], dec=x["dec"])
    return np.array([f[n] for n in names])
def cv_fit(target, names, robust=True):
    pred = np.zeros(len(X)); coefs = []
    for k in range(5):
        tr = [i for i, x in enumerate(X) if x["k"] != k]; te = [i for i, x in enumerate(X) if x["k"] == k]
        A = np.array([feats(X[i], names) for i in tr]); y = np.array([target(X[i]) for i in tr]); mask = np.ones(len(tr), bool)
        for _ in range(4 if robust else 1):
            c, *_ = np.linalg.lstsq(A[mask], y[mask], rcond=None); r = y - A @ c; s = 1.4826 * np.median(np.abs(r[mask])); mask = np.abs(r) < 3 * s
        coefs.append(c); pred[te] = np.array([feats(X[i], names) @ c for i in te])
    return pred, np.array(coefs)
def r2(target, pred):
    y = np.array([target(x) for x in X]); r = y - pred; mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    return 1 - mad(r) ** 2 / mad(y - np.median(y)) ** 2, mad(r)
def score_heading(dpsi):  # turn the camera-foot offset by dpsi (deg) per frame
    tot = 0
    for x, d in zip(X, dpsi):
        c, s_ = math.cos(math.radians(d)), math.sin(math.radians(d)); n, e = x["ax"]; n2, e2 = n * c - e * s_, n * s_ + e * c
        lat = x["glat"] - n2 / 111320.0; lon = x["glon"] - e2 / (111320.0 * math.cos(math.radians(x["glat"])))
        tot += pts(math.hypot((lat - x["tl"]) * 111320.0, (lon - x["tn"]) * 111320.0 * math.cos(math.radians(x["tl"]))), x["s"])
    return tot / (10.0 * len(X))
rot = lambda x: x["rot"]
print(f"image heading error (H rotation): median {np.median([x['rot'] for x in X]):+.2f} deg, robust SD {1.4826*np.median(np.abs(np.array([x['rot'] for x in X])-np.median([x['rot'] for x in X]))):.2f}; WMM declination {np.median([x['dec'] for x in X]):+.2f}")
print(f"score replay: no heading change {score_heading(np.zeros(len(X))):.4f}; declination only {score_heading(np.array([x['dec'] for x in X])):.4f}; minus declination {score_heading(-np.array([x['dec'] for x in X])):.4f}")
for sign in (1, -1):
    print(f"  image heading (all of the H rotation, sign {sign:+d}): {score_heading(sign * np.array([x['rot'] for x in X])):.4f}; half: {score_heading(sign * 0.5 * np.array([x['rot'] for x in X])):.4f}")
models = [["const"], ["const", "sin1", "cos1"], ["const", "sin1", "cos1", "sin2", "cos2"], ["const", "tanroll"], ["const", "pr"], ["const", "pitch", "roll"], ["const", "tanroll", "pr", "sin1", "cos1"]]
for names in models:
    pred, c = cv_fit(rot, names); q, sd = r2(rot, pred)
    print(f"heading error ~ {'+'.join(names):32s}: held-out R2 {q:+.3f}, resid SD {sd:.2f} deg | coef mean {np.round(c.mean(0), 3).tolist()} sd {np.round(c.std(0), 3).tolist()}")
for ax in (0, 1):
    tgt = lambda x, ax=ax: x["dt"][ax]
    for names in (["const"], ["const", "tanroll"], ["const", "pr"], ["const", "pitch", "roll"], ["const", "sin1", "cos1"]):
        Xh = [x for x in X if x["h"] >= 350]
        pred, c = cv_fit(tgt, names); q, sd = r2(tgt, pred)
        print(f"tilt {'xy'[ax]} correction ~ {'+'.join(names):22s}: held-out R2 {q:+.3f}, resid SD {sd:.2f} deg | coef mean {np.round(c.mean(0), 3).tolist()}")
json.dump([dict(name=x["name"], rot=x["rot"], yaw=x["yaw"], pit=x["pit"], rol=x["rol"], dec=x["dec"], h=x["h"]) for x in X], open("pose/attitude_structure.json", "w"))
