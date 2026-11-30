"""Tilt diagnosis (23 Nov, CPU replay, nothing rerun): what limits the image-tilt estimate on dev2?
Data: the 482 dumped dev2 answers (audit_1121/dev2/dump_pnp: inlier pairs, rectified query, K, R(IMU), h, tile, H), the dev2 working map, GLO-30,
the truth-implied correction dtruth (pose_fuse.py: 0.1-deg grid search of the camera-axes correction that puts the answer nearest the truth; it also
absorbs the height-independent position error, ~4.8 m -> reference noise ~atan(4.8 / h)).
Parts swapped one at a time (shipped = refined_distinct, 40th-percentile distinctiveness, PnP planar unless DEM relief >= 20 m):
  matches   grid (8-px coarse) | refined | refined_distinct (shipped) | IDEAL: map points from the truth-implied pose (same query points: same count and
            spread) + Gaussian noise of s px (0 / 0.25 / 0.5 / 1 / 2 / 4) | subsample the real refined matches to 1/2, 1/4 | central half only (spread)
  solver    IPPE+LM planar (shipped) | RANSAC PnP (outlier rejection, 2 px) | principal point +5 px (lens-model sensitivity) | DEM vs planar
  fusion    weight 0.25 (shipped) vs the weight that minimises the error (per band, per axis, 5-fold spatial CV for the score), gate 3 deg;
            aligned-camera simulation = mount constant removed first (B1 of pose_ceiling.py).
Error metric: robust SD of (estimate - dtruth - median), per axis, per band; and score of the fused answers."""
import csv, glob, hashlib, json, math, os, sys, collections
import cv2, numpy as np
ENG = "/scratch/yashm.iitp/audit_1121/engine_g1"; sys.path[:0] = [ENG, f"{ENG}/fine_bs"]
os.environ.setdefault("NADIR_UTM_LON0", "69")
from nadir.thermal import ThermalMap
from nadir.dem_height import GroundHeight
A = "/scratch/yashm.iitp/audit_1121/dev2/"
D = A + "dump_pnp"; MAP = ThermalMap(A + "eval/maps/newdev/pre/fine", "newdev"); DEM = GroundHeight(A + "dem")
FJ = {x["name"]: x for x in json.load(open(A + "fuse.json"))}
META = {r["filename"].rsplit(".", 1)[0]: r for r in csv.DictReader(open(A + "sets/metadata.csv"))}
rng = np.random.default_rng(7)


def to_original(px, meta, K, R, h):
    s = meta["gsd_m"]; n = meta["north_at_top_edge_m"] - (px[:, 1] + .5) * s; e = meta["east_at_left_edge_m"] + (px[:, 0] + .5) * s
    cam = np.c_[n, e, np.full(len(px), h)] @ R; uv = cam[:, :2] / cam[:, 2:3]; return uv @ K[:2, :2].T + K[:2, 2]


def desc(img):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    d = np.stack([cv2.GaussianBlur(np.abs(gx * math.cos(k * math.pi / 4) + gy * math.sin(k * math.pi / 4)), (0, 0), 1.5) for k in range(4)], -1)
    return (d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-3)).astype(np.float32)


def refine(qd, md, q, m, T=10, S=6):
    out = np.full((len(q), 2), np.nan); qual = np.zeros(len(q))
    for i, ((qx, qy), (mx, my)) in enumerate(zip(q, m)):
        qx, qy, mx, my = int(round(qx)), int(round(qy)), int(round(mx)), int(round(my))
        if qy - T < 0 or qx - T < 0 or qy + T + 1 > qd.shape[0] or qx + T + 1 > qd.shape[1]: continue
        if my - T - S < 0 or mx - T - S < 0 or my + T + S + 1 > md.shape[0] or mx + T + S + 1 > md.shape[1]: continue
        t = qd[qy - T:qy + T + 1, qx - T:qx + T + 1]
        if t.std() < 1e-4: continue
        c = cv2.matchTemplate(md[my - T - S:my + T + S + 1, mx - T - S:mx + T + S + 1], t, cv2.TM_SQDIFF)
        y0, x0 = np.unravel_index(np.argmin(c), c.shape)
        if 0 < y0 < c.shape[0] - 1 and 0 < x0 < c.shape[1] - 1:
            dx = 0.5 * (c[y0, x0 - 1] - c[y0, x0 + 1]) / (c[y0, x0 - 1] - 2 * c[y0, x0] + c[y0, x0 + 1] + 1e-9)
            dy = 0.5 * (c[y0 - 1, x0] - c[y0 + 1, x0]) / (c[y0 - 1, x0] - 2 * c[y0, x0] + c[y0 + 1, x0] + 1e-9)
            out[i] = (mx + (x0 - S) + np.clip(dx, -0.5, 0.5), my + (y0 - S) + np.clip(dy, -0.5, 0.5))
            qual[i] = float(np.median(c) / (c[y0, x0] + 1e-6))
    return out, qual


def pnp_planar(obj, img, K, ransac=False):
    if ransac:
        ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, None, reprojectionError=2.0, iterationsCount=200, flags=cv2.SOLVEPNP_IPPE)
        if not ok or inl is None or len(inl) < 20: return None
        sel = inl.ravel(); obj, img = obj[sel], img[sel]
    ok, rvs, tvs, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE); best = None
    for rv, tv in zip(rvs or [], tvs or []):
        Rw, _ = cv2.Rodrigues(rv)
        if (-Rw.T @ tv.ravel())[2] >= 0: continue
        rv2, tv2 = cv2.solvePnPRefineLM(obj, img, K, None, rv.copy(), tv.copy()); pr, _ = cv2.projectPoints(obj, rv2, tv2, K, None)
        rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
        if best is None or rep < best[0]: best = (rep, cv2.Rodrigues(rv2)[0])
    return None if best is None else best[1]


def pnp_dem(obj, img, K, R, h):
    Rw2c0 = R.T; C0 = np.array([0.0, 0.0, -h]); rv0, _ = cv2.Rodrigues(Rw2c0); tv0 = -Rw2c0 @ C0
    ok, rv, tv = cv2.solvePnP(obj, img, K, None, rv0, tv0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    return cv2.Rodrigues(rv)[0] if ok else None


def tilt_of(Rw, R):
    return None if Rw is None else np.degrees(cv2.Rodrigues(R.T @ Rw.T)[0].ravel())[:2]


def rotc(dx, dy):
    return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]


def fold(m):
    c = (int(float(m["lat_gtruth"]) * 111.32), int(float(m["lon_gtruth"]) * 111.32 * math.cos(math.radians(27.1)))); return int(hashlib.sha256(repr(c).encode()).hexdigest(), 16) % 5


pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20

from multiprocessing import Pool
def one(name):
    try:
        z = np.load(f"{D}/{name}.npz"); P = z["inlier_pts"]
        K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); tile = json.loads(str(z["tile"])); th, tw = z["shape"]
        if len(P) < 30 or name not in META: return None
        clat, clon = (tile["lat_min"] + tile["lat_max"]) / 2, (tile["lon_min"] + tile["lon_max"]) / 2
        crop = MAP.crop(clat, clon, tw * g, th * g, g); crop = crop if crop.ndim == 2 else crop.mean(-1)
        if crop.shape[:2] != (th, tw): crop = cv2.resize(crop.astype(np.float32), (int(tw), int(th)))
        q = P[:, :2]; mr, qual = refine(desc(z["rect"]), desc(crop), q, P[:, 2:]); ok = np.isfinite(mr[:, 0])
        okd = ok & (qual >= np.percentile(qual[ok], 40)) if ok.sum() > 50 else ok
        if okd.sum() < 30: return None
        img = to_original(q[okd], meta, K, R, h); mm = mr[okd]
        n_ = (th / 2 - mm[:, 1]) * g; e_ = (mm[:, 0] - tw / 2) * g
        obj = np.c_[n_, e_, np.zeros(len(mm))].astype(np.float64)
        Rw = pnp_planar(obj, img, K)
        if Rw is None: return None
        # residual of the planar pose
        ok2, rvs, tvs, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
        best = None
        for rv, tv in zip(rvs, tvs):
            rv2, tv2 = cv2.solvePnPRefineLM(obj, img, K, None, rv.copy(), tv.copy()); pr, _ = cv2.projectPoints(obj, rv2, tv2, K, None)
            Rw_, _ = cv2.Rodrigues(rv2)
            if (-Rw_.T @ tv2.ravel())[2] >= 0: continue
            rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
            if best is None or rep < best[0]: best = (rep, rv2, tv2, pr.reshape(-1, 2))
        rep, rv2, tv2, pr = best
        res = img - pr
        cam_h = float(-(cv2.Rodrigues(rv2)[0].T @ tv2.ravel())[2])
        la = clat + n_ / 111320.0; lo = clon + e_ / (111320.0 * math.cos(math.radians(clat)))
        g0 = DEM.ground(clat, clon) or 0.0
        dz = np.array([((DEM.ground(a, b) or g0) - g0) for a, b in zip(la, lo)])
        tilt = tilt_of(cv2.Rodrigues(rv2)[0], R)
        return dict(name=name, h=h, img=img.round(2).tolist(), res=res.round(3).tolist(), lat=la.tolist(), lon=lo.tolist(), dz=dz.round(1).tolist(),
                    R=R.tolist(), K=K.tolist(), tilt=tilt.tolist(), T=FJ[name]["dtruth"], cam_h=cam_h, rep=rep, k=fold(META[name]), g=g)
    except Exception as ex:
        return dict(name=name, err=repr(ex)[:120])
with Pool(46) as p:
    R_ = p.map(one, sorted(FJ))
R_ = [r for r in R_ if r and "err" not in r]
json.dump(R_, open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/resid_dev2.json", "w"))
print("frames", len(R_))
