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
rows = []
names = sorted(FJ)
if len(sys.argv) > 2:
    names = names[:int(sys.argv[2])]
if os.environ.get("SHARD"):
    names = names[int(os.environ["SHARD"])::int(os.environ["NSH"])]
    rng = np.random.default_rng(7 + int(os.environ["SHARD"]))
for name in names:
    z = np.load(f"{D}/{name}.npz"); P = z["inlier_pts"]
    if len(P) < 30 or name not in META: continue
    K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); tile = json.loads(str(z["tile"])); th, tw = z["shape"]; H = z["H"]
    m_ = META[name]; T = np.array(FJ[name]["dtruth"], float)
    clat, clon = (tile["lat_min"] + tile["lat_max"]) / 2, (tile["lon_min"] + tile["lon_max"]) / 2
    crop = MAP.crop(clat, clon, tw * g, th * g, g); crop = crop if crop.ndim == 2 else crop.mean(-1)
    if crop.shape[:2] != (th, tw): crop = cv2.resize(crop.astype(np.float32), (int(tw), int(th)))
    q = P[:, :2]; mg = P[:, 2:]
    mr, qual = refine(desc(z["rect"]), desc(crop), q, mg); ok = np.isfinite(mr[:, 0])
    okd = ok & (qual >= np.percentile(qual[ok], 40)) if ok.sum() > 50 else ok
    img_all = to_original(q, meta, K, R, h)
    to_obj = lambda mm: np.c_[(th / 2 - mm[:, 1]) * g, (mm[:, 0] - tw / 2) * g, np.zeros(len(mm))].astype(np.float64)
    # DEM relief across the shipped points (gate 20 m)
    def dem_z(mm):
        n = (th / 2 - mm[:, 1]) * g; e = (mm[:, 0] - tw / 2) * g
        la = clat + n / 111320.0; lo = clon + e / (111320.0 * math.cos(math.radians(clat))); g0 = DEM.ground(clat, clon) or 0.0
        return np.array([-((DEM.ground(a, b) or g0) - g0) for a, b in zip(la, lo)])
    est = {}
    def run(key, mm, sel, Kx=K, ransac=False, dem=False):
        if sel.sum() < 30: return
        obj = to_obj(mm[sel]); im = img_all[sel]
        if dem:
            zz = dem_z(mm[sel])
            if np.abs(zz).max() < 20: return
            obj[:, 2] = zz; t = tilt_of(pnp_dem(obj, im, Kx, R, h), R)
        else:
            t = tilt_of(pnp_planar(obj, im, Kx, ransac), R)
        if t is not None: est[key] = t.tolist()
    allq = np.ones(len(q), bool)
    run("grid", mg, allq); run("refined", mr, ok); run("shipped", mr, okd); run("shipped+dem20", mr, okd, dem=True)
    run("shipped_ransac", mr, okd, ransac=True)
    Kp = K.copy(); Kp[0, 2] += 5; Kp[1, 2] += 5; run("shipped_pp+5", mr, okd, Kx=Kp)
    # count: subsample the shipped set
    idx = np.flatnonzero(okd)
    for frac in (0.5, 0.25):
        if len(idx) * frac >= 30:
            s_ = np.zeros(len(q), bool); s_[rng.choice(idx, int(len(idx) * frac), replace=False)] = True; run("sub%.2f" % frac, mr, s_)
    # spread: only the central half of the frame (query points within 50 % of the frame half-size of the centre)
    cx, cy = K[0, 2], K[1, 2]; W0, H0 = 2 * cx, 2 * cy
    cen = okd & (np.abs(img_all[:, 0] - cx) < 0.25 * W0) & (np.abs(img_all[:, 1] - cy) < 0.25 * H0)
    run("central", mr, cen)
    # IDEAL matches: the same query points, map points from the truth-implied pose (camera over the crop centre ground point of the dumped H, flat ground)
    Rt = R @ rotc(*T)
    gp = H @ np.r_[z["centre"], 1.0]; gx_, gy_ = gp[0] / gp[2], gp[1] / gp[2]
    gn, ge = (th / 2 - gy_) * g, (gx_ - tw / 2) * g                                   # ground point of the image centre in crop metres (n, e)
    r3 = Rt[:, 2]; camn, came = gn - h * r3[0] / r3[2], ge - h * r3[1] / r3[2]          # camera such that the TRUE pose maps the centre to the matched ground point
    rays = np.c_[img_all, np.ones(len(q))] @ np.linalg.inv(K).T @ Rt.T                  # world (n, e, d) directions
    gt_n = camn + h * rays[:, 0] / rays[:, 2]; gt_e = came + h * rays[:, 1] / rays[:, 2]
    m_ideal = np.c_[gt_e / g + tw / 2, th / 2 - gt_n / g]
    sel = okd.copy()
    for s_px in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        run("ideal_%g" % s_px, m_ideal + rng.normal(0, s_px, m_ideal.shape), sel)
    # spread / count descriptors of the shipped set
    sp = img_all[okd]
    spread = float(np.sqrt(np.linalg.eigvalsh(np.cov(sp.T))[0]) / W0) if okd.sum() > 3 else float("nan")
    # answer for the fusion replay
    glat = tile["lat_max"] - gy_ / th * (tile["lat_max"] - tile["lat_min"]); glon = tile["lon_min"] + gx_ / tw * (tile["lon_max"] - tile["lon_min"])
    rows.append(dict(name=name, h=h, n=int(len(q)), n_ship=int(okd.sum()), spread=spread, T=T.tolist(), est=est, R=R.tolist(), glat=glat, glon=glon,
                     tl=float(m_["lat_gtruth"]), tn=float(m_["lon_gtruth"]), s=math.hypot(8, 3 * max(float(m_["alt"]), 100) / float(m_["cam_fx"])), k=fold(m_)))
json.dump(rows, open(sys.argv[1], "w"))
print("frames", len(rows), flush=True)
