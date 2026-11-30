"""Step 3 (23 Nov): tilt-height / focal coupling. On the shipped matches with GLO-30 heights (the best variant of step 2), re-solve the tilt
(a) free 6-DoF (reference), (b) with the focal length scaled by 0.972 (the earlier -2.8 % focal / altitude-scale finding),
(c) with the camera HEIGHT fixed to the given height (5-DoF: rotation + horizontal position; scipy least squares),
(d) as (c) with the height scaled by the matched-scale proxy is not available here -> skipped.
Tilt error vs dtruth per band and the fusion score (band weight 0.5 / 0.25)."""
import json, math, sys, collections
import cv2, numpy as np
from scipy.optimize import least_squares
R = json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/resid_dev2.json")); TA = {r["name"]: r for r in json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/tilt_all.json"))}
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]; band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def rotc(dx, dy): return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]
def err_m(r, dxy):
    Rr = np.array(r["R"]) @ rotc(*dxy); v = Rr[:, 2]; ne = r["h"] * v[:2] / v[2]
    lat = r["glat"] - ne[0] / 111320.0; lon = r["glon"] - ne[1] / (111320.0 * math.cos(math.radians(r["glat"])))
    return math.hypot((lat - r["tl"]) * 111320.0, (lon - r["tn"]) * 111320.0 * math.cos(math.radians(r["tl"])))
def tilt(Rm, rv): return np.degrees(cv2.Rodrigues(Rm.T @ cv2.Rodrigues(rv)[0].T)[0].ravel())[:2]
out = []
for r in R:
    img = np.array(r["img"], float); K = np.array(r["K"]); Rm = np.array(r["R"]); h = r["h"]
    la, lo = np.array(r["lat"]), np.array(r["lon"]); la0, lo0 = la.mean(), lo.mean()
    n = (la - la0) * 111320.0; e = (lo - lo0) * 111320.0 * math.cos(math.radians(la0)); dz = np.array(r["dz"]); zc = -(dz - np.median(dz))
    obj = np.c_[n, e, zc].astype(np.float64); obj0 = np.c_[n, e, np.zeros_like(n)]
    ok, rvs, tvs, _ = cv2.solvePnPGeneric(obj0, img, K, None, flags=cv2.SOLVEPNP_IPPE); best = None
    for rv, tv in zip(rvs or [], tvs or []):
        rv2, tv2 = cv2.solvePnPRefineLM(obj0, img, K, None, rv.copy(), tv.copy()); Rw, _ = cv2.Rodrigues(rv2)
        if (-Rw.T @ tv2.ravel())[2] >= 0: continue
        pr, _ = cv2.projectPoints(obj0, rv2, tv2, K, None); rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
        if best is None or rep < best[0]: best = (rep, rv2, tv2)
    if best is None: continue
    ok3, rv3, tv3 = cv2.solvePnP(obj, img, K, None, best[1].copy(), best[2].copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    Kf = K.copy(); Kf[0, 0] *= 0.972; Kf[1, 1] *= 0.972
    okf, rvf, tvf = cv2.solvePnP(obj, img, Kf, None, rv3.copy(), tv3.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    C3 = -(cv2.Rodrigues(rv3)[0].T @ tv3.ravel())                 # camera centre (n, e, down) in the object frame
    hz = float(np.median(zc))                                      # ground reference ~0 (z down = -height)
    hfree = float(-C3[2])
    def resid(p):
        Rw = cv2.Rodrigues(p[:3])[0]; C = np.array([p[3], p[4], -h]); tv = -Rw @ C
        pr, _ = cv2.projectPoints(obj, p[:3], tv, K, None); return (pr.reshape(-1, 2) - img).ravel()
    p0 = np.r_[rv3.ravel(), C3[0], C3[1]]
    sol = least_squares(resid, p0, method="lm")
    out.append(dict(name=r["name"], h=h, T=np.array(r["T"]), free=tilt(Rm, rv3), focal=tilt(Rm, rvf) if okf else tilt(Rm, rv3), hfix=tilt(Rm, sol.x[:3]),
                    hratio=hfree / h))
print("frames", len(out), "| PnP free height / given height: median %.3f, p10 %.3f p90 %.3f" % (np.median([x["hratio"] for x in out]), np.percentile([x["hratio"] for x in out], 10), np.percentile([x["hratio"] for x in out], 90)))
for b in ["%d-%d" % x for x in BANDS] + [">=350"]:
    S = [x for x in out if (b == ">=350" and x["h"] >= 350) or (b != ">=350" and band(x["h"]) == b)]
    line = "  %-10s n %3d" % (b, len(S))
    for k in ("free", "focal", "hfix"):
        E = np.array([x[k] - x["T"] for x in S]); line += " | %-5s x %.2f y %.2f" % (k, rsd(E[:, 0]), rsd(E[:, 1]))
    print(line)
for k in ("free", "focal", "hfix"):
    tot = n = 0; byb = collections.Counter(); nb = collections.Counter()
    for x in out:
        r = TA.get(x["name"])
        if r is None: continue
        d = x[k] if np.hypot(*x[k]) <= 3 else np.zeros(2); w = 0.5 if x["h"] >= 350 else 0.25
        p = pts(err_m(r, w * d), r["s"]); tot += p; n += 1; byb[band(x["h"])] += p; nb[band(x["h"])] += 1
    print("  fusion (band weight) with %-5s acc %.4f %s" % (k, tot / (10.0 * n), {b: round(byb[b] / (10.0 * nb[b]), 3) for b in sorted(nb)}))
