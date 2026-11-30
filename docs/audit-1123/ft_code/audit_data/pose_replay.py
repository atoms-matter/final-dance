"""Round 3 (23 Nov): one replay for both sets from pose dumps. pose_replay.py SET OUT_PREFIX   (SET = dev2 | d1)
Per answered frame: shipped refined matches (oriented-gradient sub-pixel, 40th-percentile distinctiveness), truth-implied correction dtruth (0.1-deg grid),
tilt estimates: planar (shipped engine path on flat sets), 3D with GLO-30 heights (no gate), MAP (5a: reprojection Huber + IMU tilt / heading / height priors),
PnP covariance of the 3D solve (per-frame weight). Writes OUT_PREFIX_rec.json (estimates, for scoring) and OUT_PREFIX_resid.json (residual fields, step 2)."""
import csv, glob, hashlib, json, math, os, sys
import cv2, numpy as np
from scipy.optimize import least_squares
ENG = "/scratch/yashm.iitp/audit_1121/engine_g1"; sys.path[:0] = [ENG, f"{ENG}/fine_bs"]
S, OUTP = sys.argv[1], sys.argv[2]
A = "/scratch/yashm.iitp/audit_1121/"
if S == "dev2":
    os.environ.setdefault("NADIR_UTM_LON0", "69")
    D = A + "dev2/dump_pnp"; MAPDIR, MAPNAME = A + "dev2/eval/maps/newdev/pre/fine", "newdev"; DEMDIR = A + "dev2/dem"; METAP = A + "dev2/sets/metadata.csv"; LAT0 = 27.1
else:
    os.environ.setdefault("NADIR_UTM_LON0", "75")
    D = A + "d1_dump"; MAPDIR, MAPNAME = "/scratch/yashm.iitp/full_v/eval/maps/d1/pre/fine", "d1"; DEMDIR = A + "dem"; METAP = "/scratch/yashm.iitp/full_v/eval/sets/d1raw/metadata.csv"; LAT0 = 19.1
from nadir.thermal import ThermalMap
from nadir.dem_height import GroundHeight
DEM = GroundHeight(DEMDIR)
_MAP = None
META = {r["filename"].rsplit(".", 1)[0]: r for r in csv.DictReader(open(METAP))}
S_T = {"0-350": 1.70, "350-1000": 0.77, "1000-1500": 0.75, "1500-3100": 0.89}   # per-band IMU tilt RMS incl. mount (dev2 dumps, step 4); fixed before d1 results
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]; band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])


def mapc():
    global _MAP
    if _MAP is None:
        _MAP = ThermalMap(MAPDIR, MAPNAME)
    return _MAP


def to_original(px, meta, K, R, h):
    s = meta["gsd_m"]; n = meta["north_at_top_edge_m"] - (px[:, 1] + .5) * s; e = meta["east_at_left_edge_m"] + (px[:, 0] + .5) * s
    cam = np.c_[n, e, np.full(len(px), h)] @ R; uv = cam[:, :2] / cam[:, 2:3]; return uv @ K[:2, :2].T + K[:2, 2]


def desc(img):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    d = np.stack([cv2.GaussianBlur(np.abs(gx * math.cos(k * math.pi / 4) + gy * math.sin(k * math.pi / 4)), (0, 0), 1.5) for k in range(4)], -1)
    return (d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-3)).astype(np.float32)


def refine(qd, md, q, m, T=10, Sr=6):
    out = np.full((len(q), 2), np.nan); qual = np.zeros(len(q))
    for i, ((qx, qy), (mx, my)) in enumerate(zip(q, m)):
        qx, qy, mx, my = int(round(qx)), int(round(qy)), int(round(mx)), int(round(my))
        if qy - T < 0 or qx - T < 0 or qy + T + 1 > qd.shape[0] or qx + T + 1 > qd.shape[1]: continue
        if my - T - Sr < 0 or mx - T - Sr < 0 or my + T + Sr + 1 > md.shape[0] or mx + T + Sr + 1 > md.shape[1]: continue
        t = qd[qy - T:qy + T + 1, qx - T:qx + T + 1]
        if t.std() < 1e-4: continue
        c = cv2.matchTemplate(md[my - T - Sr:my + T + Sr + 1, mx - T - Sr:mx + T + Sr + 1], t, cv2.TM_SQDIFF)
        y0, x0 = np.unravel_index(np.argmin(c), c.shape)
        if 0 < y0 < c.shape[0] - 1 and 0 < x0 < c.shape[1] - 1:
            dx = 0.5 * (c[y0, x0 - 1] - c[y0, x0 + 1]) / (c[y0, x0 - 1] - 2 * c[y0, x0] + c[y0, x0 + 1] + 1e-9)
            dy = 0.5 * (c[y0 - 1, x0] - c[y0 + 1, x0]) / (c[y0 - 1, x0] - 2 * c[y0, x0] + c[y0 + 1, x0] + 1e-9)
            out[i] = (mx + (x0 - Sr) + np.clip(dx, -0.5, 0.5), my + (y0 - Sr) + np.clip(dy, -0.5, 0.5))
            qual[i] = float(np.median(c) / (c[y0, x0] + 1e-6))
    return out, qual


def rotc(dx, dy):
    return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]


def rel_tilt(Rimu, Rw2c):
    return np.degrees(cv2.Rodrigues(Rimu.T @ Rw2c.T)[0].ravel())   # camera axes: x, y = tilt, z = heading


def fold(m):
    c = (int(float(m["lat_gtruth"]) * 111.32), int(float(m["lon_gtruth"]) * 111.32 * math.cos(math.radians(LAT0)))); return int(hashlib.sha256(repr(c).encode()).hexdigest(), 16) % 5


def one(path):
    name = os.path.basename(path)[:-4]
    try:
        m_ = META.get(name)
        z = np.load(path); P = z["inlier_pts"]
        if m_ is None or len(P) < 30: return None
        K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); tile = json.loads(str(z["tile"])); th, tw = [int(v) for v in z["shape"]]; H = z["H"]
        clat, clon = (tile["lat_min"] + tile["lat_max"]) / 2, (tile["lon_min"] + tile["lon_max"]) / 2
        crop = z["crop"] if "crop" in z.files and z["crop"].size else None
        if crop is None or tuple(crop.shape[:2]) != (th, tw):
            crop = mapc().crop(clat, clon, tw * g, th * g, g)
        crop = crop if crop.ndim == 2 else crop.mean(-1)
        if crop.shape[:2] != (th, tw): crop = cv2.resize(crop.astype(np.float32), (tw, th))
        q = P[:, :2]; mr, qual = refine(desc(z["rect"]), desc(crop), q, P[:, 2:]); ok = np.isfinite(mr[:, 0])
        okd = ok & (qual >= np.percentile(qual[ok], 40)) if ok.sum() > 50 else ok
        if okd.sum() < 30: return None
        img = to_original(q[okd], meta, K, R, h); mm = mr[okd]
        n_ = (th / 2 - mm[:, 1]) * g; e_ = (mm[:, 0] - tw / 2) * g
        la = clat + n_ / 111320.0; lo = clon + e_ / (111320.0 * math.cos(math.radians(clat)))
        g0 = DEM.ground(clat, clon) or 0.0
        dz = np.array([((DEM.ground(a, b) or g0) - g0) for a, b in zip(la, lo)]); zc = -(dz - np.median(dz))
        obj0 = np.c_[n_, e_, np.zeros_like(n_)]; obj3 = np.c_[n_, e_, zc]
        okp, rvs, tvs, _ = cv2.solvePnPGeneric(obj0, img, K, None, flags=cv2.SOLVEPNP_IPPE); best = None
        for rv, tv in zip(rvs or [], tvs or []):
            rv2, tv2 = cv2.solvePnPRefineLM(obj0, img, K, None, rv.copy(), tv.copy()); Rw, _ = cv2.Rodrigues(rv2)
            if (-Rw.T @ tv2.ravel())[2] >= 0: continue
            pr, _ = cv2.projectPoints(obj0, rv2, tv2, K, None); rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
            if best is None or rep < best[0]: best = (rep, rv2, tv2, pr.reshape(-1, 2))
        if best is None: return None
        rep0, rvp, tvp, prp = best
        ok3, rv3, tv3 = cv2.solvePnP(obj3, img, K, None, rvp.copy(), tvp.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        pr3, J = cv2.projectPoints(obj3, rv3, tv3, K, None); res3 = img - pr3.reshape(-1, 2)
        s2 = float((res3 ** 2).sum() / max(2 * len(img) - 6, 1)); spx = math.sqrt(s2)
        try:
            C = s2 * np.linalg.inv(J[:, :6].T @ J[:, :6]); var3 = float(np.degrees(np.sqrt(max(C[0, 0] + C[1, 1], 0))) ** 2 / 2)
        except np.linalg.LinAlgError:
            var3 = float("nan")
        Rw3 = cv2.Rodrigues(rv3)[0]; C3 = -(Rw3.T @ tv3.ravel())
        # ---- 5a MAP: reprojection (Huber by IRLS) + IMU tilt / heading / height priors
        st = math.radians(S_T[band(h)]); sy = math.radians(2.0); sh = 0.03 * h; Rimu_w2c = R.T
        def resid(p, wts):
            rv = p[:3]; Cc = p[3:6]; Rw = cv2.Rodrigues(rv)[0]; tv = -Rw @ Cc
            pr, _ = cv2.projectPoints(obj3, rv, tv, K, None); r = ((pr.reshape(-1, 2) - img) / spx) * wts[:, None]
            d = cv2.Rodrigues(R.T @ Rw.T)[0].ravel()                    # camera-axes rotation from IMU (rad)
            return np.r_[r.ravel(), d[0] / st, d[1] / st, d[2] / sy, (-Cc[2] - h) / sh]
        p = np.r_[cv2.Rodrigues(Rimu_w2c)[0].ravel(), C3[0], C3[1], -h]
        wts = np.ones(len(img))
        for _ in range(3):
            sol = least_squares(resid, p, args=(wts,), method="lm", max_nfev=200)
            p = sol.x; rr = resid(p, np.ones(len(img)))[:2 * len(img)].reshape(-1, 2)
            a = np.hypot(rr[:, 0], rr[:, 1]); wts = np.minimum(1.0, 1.5 / np.maximum(a, 1e-6)) ** 0.5
        Rm = cv2.Rodrigues(p[:3])[0]
        dmap = rel_tilt(R, Rm); hmap = float(-p[5])
        gp = H @ np.r_[z["centre"], 1.0]; gx_, gy_ = gp[0] / gp[2], gp[1] / gp[2]
        glat = tile["lat_max"] - gy_ / th * (tile["lat_max"] - tile["lat_min"]); glon = tile["lon_min"] + gx_ / tw * (tile["lon_max"] - tile["lon_min"])
        tl, tn = float(m_["lat_gtruth"]), float(m_["lon_gtruth"]); s = math.hypot(8, 3 * max(float(m_["alt"]), 100) / float(m_["cam_fx"]))
        def err(dxy, hs=1.0):
            v = (R @ rotc(*dxy))[:, 2]; ne = h * hs * v[:2] / v[2]
            lat = glat - ne[0] / 111320.0; lon = glon - ne[1] / (111320.0 * math.cos(math.radians(glat)))
            return math.hypot((lat - tl) * 111320.0, (lon - tn) * 111320.0 * math.cos(math.radians(tl)))
        bestT = min(((err((dx, dy)), dx, dy) for dx in np.arange(-3, 3.01, 0.1) for dy in np.arange(-3, 3.01, 0.1)))
        T = [bestT[1], bestT[2]]
        rec = dict(name=name, h=h, s=s, k=fold(m_), R=R.tolist(), glat=glat, glon=glon, tl=tl, tn=tn, T=T, n=int(okd.sum()), spx=spx, var3=var3,
                   relief=float(np.percentile(dz, 95) - np.percentile(dz, 5)), hratio_pnp=float(-C3[2] / h), hmap=hmap,
                   est=dict(planar=rel_tilt(R, cv2.Rodrigues(rvp)[0])[:2].tolist(), dem3d=rel_tilt(R, Rw3)[:2].tolist(), map=dmap[:2].tolist()), map_yaw=float(dmap[2]))
        resid_rec = dict(name=name, h=h, img=img.round(2).tolist(), res=(img - prp).round(3).tolist(), lat=la.tolist(), lon=lo.tolist(), dz=dz.round(1).tolist(), R=R.tolist(), K=K.tolist(),
                         tilt=rec["est"]["planar"], T=T, rep=rep0, k=rec["k"], g=g)
        return rec, resid_rec
    except Exception as ex:  # noqa: BLE001
        return dict(name=name, err=repr(ex)[:160])


if __name__ == "__main__":
    from multiprocessing import Pool
    files = sorted(glob.glob(D + "/*.npz"))
    with Pool(int(os.environ.get("PROCS", 46))) as pool:
        out = pool.map(one, files, chunksize=2)
    errs = [o for o in out if isinstance(o, dict)]
    good = [o for o in out if isinstance(o, tuple)]
    json.dump([g_[0] for g_ in good], open(OUTP + "_rec.json", "w")); json.dump([g_[1] for g_ in good], open(OUTP + "_resid.json", "w"))
    print(S, "dumps", len(files), "replayed", len(good), "errors", len(errs), errs[:3])
