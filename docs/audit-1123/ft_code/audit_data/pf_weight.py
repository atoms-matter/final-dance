"""Step 4 (23 Nov): per-frame fusion weight from the frame's own tilt uncertainty (dev2 dumps, the GLO-30 3D tilt of step 2).
s_i^2 = c_band * (PnP covariance of the two tilt components: residual variance x (J^T J)^-1, rotation block); c_band sets the band median to the measured
band error (dtruth-based; note: uses the reference once per band, like the band weight). w_i = s_imu^2 / (s_imu^2 + s_i^2), s_imu = RMS of dtruth per band
(includes the mount offset, as the band weight's choice does). Compared with the band weight 0.5 / 0.25 on the same estimates."""
import json, math, sys, collections
import cv2, numpy as np
R = json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/resid_dev2.json")); TA = {r["name"]: r for r in json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/tilt_all.json"))}
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]; band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def rotc(dx, dy): return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]
def err_m(r, dxy):
    Rr = np.array(r["R"]) @ rotc(*dxy); v = Rr[:, 2]; ne = r["h"] * v[:2] / v[2]
    lat = r["glat"] - ne[0] / 111320.0; lon = r["glon"] - ne[1] / (111320.0 * math.cos(math.radians(r["glat"])))
    return math.hypot((lat - r["tl"]) * 111320.0, (lon - r["tn"]) * 111320.0 * math.cos(math.radians(r["tl"])))
X = []
for r in R:
    img = np.array(r["img"], float); K = np.array(r["K"]); Rm = np.array(r["R"]); h = r["h"]
    la, lo = np.array(r["lat"]), np.array(r["lon"]); la0, lo0 = la.mean(), lo.mean()
    n = (la - la0) * 111320.0; e = (lo - lo0) * 111320.0 * math.cos(math.radians(la0)); dz = np.array(r["dz"])
    obj = np.c_[n, e, -(dz - np.median(dz))].astype(np.float64); obj0 = np.c_[n, e, np.zeros_like(n)]
    ok, rvs, tvs, _ = cv2.solvePnPGeneric(obj0, img, K, None, flags=cv2.SOLVEPNP_IPPE); best = None
    for rv, tv in zip(rvs or [], tvs or []):
        rv2, tv2 = cv2.solvePnPRefineLM(obj0, img, K, None, rv.copy(), tv.copy()); Rw, _ = cv2.Rodrigues(rv2)
        if (-Rw.T @ tv2.ravel())[2] >= 0: continue
        pr, _ = cv2.projectPoints(obj0, rv2, tv2, K, None); rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
        if best is None or rep < best[0]: best = (rep, rv2, tv2)
    if best is None: continue
    ok3, rv3, tv3 = cv2.solvePnP(obj, img, K, None, best[1].copy(), best[2].copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    pr, J = cv2.projectPoints(obj, rv3, tv3, K, None); res = img - pr.reshape(-1, 2)
    J = J[:, :6]; s2 = float((res ** 2).sum() / max(2 * len(img) - 6, 1))
    try:
        cov = s2 * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        continue
    # rotation-vector covariance -> camera-axes tilt (small angles): tilt = R_imu^T applied rotation; use the rvec block mapped by R_imu^T
    Rw = cv2.Rodrigues(rv3)[0]; Mx = Rm.T @ Rw.T  # not needed exactly: use the rvec block in the camera frame (rvec is world->camera)
    C = cov[:3, :3]
    var_tilt = float(np.degrees(np.sqrt(max(C[0, 0] + C[1, 1], 0))) ** 2 / 2)
    t = np.degrees(cv2.Rodrigues(Rm.T @ Rw.T)[0].ravel())[:2]
    X.append(dict(name=r["name"], h=h, T=np.array(r["T"]), t=t, v=var_tilt, n=len(img)))
# calibration per band
cal, simu = {}, {}
for b in ["%d-%d" % x for x in BANDS]:
    S = [x for x in X if band(x["h"]) == b]
    E = np.array([x["t"] - x["T"] for x in S]); meas = math.sqrt((rsd(E[:, 0]) ** 2 + rsd(E[:, 1]) ** 2) / 2)
    cal[b] = meas ** 2 / np.median([x["v"] for x in S]); T_ = np.array([x["T"] for x in S]); simu[b] = math.sqrt((T_ ** 2).mean())
    rho = np.corrcoef(np.argsort(np.argsort([x["v"] for x in S])), np.argsort(np.argsort(np.hypot(*(E - np.median(E, 0)).T))))[0, 1]
    print("band %-10s n %3d | measured image error %.2f deg | IMU RMS (incl. mount) %.2f | Spearman(PnP-covariance sd, |error|) %+.2f" % (b, len(S), meas, simu[b], rho))
def total(wf):
    tot = n = 0; byb = collections.Counter(); nb = collections.Counter()
    for x in X:
        r = TA.get(x["name"])
        if r is None: continue
        d = x["t"] if np.hypot(*x["t"]) <= 3 else np.zeros(2)
        p = pts(err_m(r, wf(x) * d), r["s"]); tot += p; n += 1; byb[band(x["h"])] += p; nb[band(x["h"])] += 1
    return tot / (10.0 * n), {b: round(byb[b] / (10.0 * nb[b]), 3) for b in sorted(nb)}
bw = lambda x: 0.5 if x["h"] >= 350 else 0.25
pf = lambda x: simu[band(x["h"])] ** 2 / (simu[band(x["h"])] ** 2 + cal[band(x["h"])] * x["v"])
bayes_band = lambda x: simu[band(x["h"])] ** 2 / (simu[band(x["h"])] ** 2 + cal[band(x["h"])] * np.median([y["v"] for y in X if band(y["h"]) == band(x["h"])]))
for nm, f in (("band weight 0.5 / 0.25", bw), ("Bayes weight per band (error model)", bayes_band), ("per-frame weight (PnP covariance)", pf)):
    a, b = total(f); print("  %-38s acc %.4f %s" % (nm, a, b))
print("  per-frame weights >= 350 m: median %.2f, p10 %.2f, p90 %.2f" % (np.median([pf(x) for x in X if x["h"] >= 350]), np.percentile([pf(x) for x in X if x["h"] >= 350], 10), np.percentile([pf(x) for x in X if x["h"] >= 350], 90)))
