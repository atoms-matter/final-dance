"""Step 2 follow-up: the relief link. Tilt from the same shipped matches with the GLO-30 heights in the PnP (3D, IMU start) for ALL frames (no 20 m gate),
vs planar; tilt error per band and the fusion score (dev2 dumps). Also: relief-only gate variants (5 / 10 m)."""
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
out = []
for r in R:
    img = np.array(r["img"], float); K = np.array(r["K"]); Rm = np.array(r["R"]); h = r["h"]
    la, lo = np.array(r["lat"]), np.array(r["lon"]); la0, lo0 = la.mean(), lo.mean()
    n = (la - la0) * 111320.0; e = (lo - lo0) * 111320.0 * math.cos(math.radians(la0)); dz = np.array(r["dz"])
    obj3 = np.c_[n, e, -(dz - np.median(dz))].astype(np.float64)
    # IMU start: camera above the matched centroid
    rv0, _ = cv2.Rodrigues(Rm.T)
    # camera position from the planar solve (translation) to start the 3D one
    ok, rvs, tvs, _ = cv2.solvePnPGeneric(np.c_[n, e, np.zeros_like(n)], img, K, None, flags=cv2.SOLVEPNP_IPPE)
    best = None
    for rv, tv in zip(rvs or [], tvs or []):
        rv2, tv2 = cv2.solvePnPRefineLM(np.c_[n, e, np.zeros_like(n)], img, K, None, rv.copy(), tv.copy()); Rw, _ = cv2.Rodrigues(rv2)
        if (-Rw.T @ tv2.ravel())[2] >= 0: continue
        pr, _ = cv2.projectPoints(np.c_[n, e, np.zeros_like(n)], rv2, tv2, K, None); rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
        if best is None or rep < best[0]: best = (rep, rv2, tv2)
    if best is None: continue
    ok3, rv3, tv3 = cv2.solvePnP(obj3, img, K, None, best[1].copy(), best[2].copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    tp = np.degrees(cv2.Rodrigues(Rm.T @ cv2.Rodrigues(best[1])[0].T)[0].ravel())[:2]
    t3 = np.degrees(cv2.Rodrigues(Rm.T @ cv2.Rodrigues(rv3)[0].T)[0].ravel())[:2] if ok3 else tp
    rel = float(np.percentile(dz, 95) - np.percentile(dz, 5))
    out.append(dict(name=r["name"], h=h, T=np.array(r["T"]), tp=tp, t3=t3, rel=rel))
print("frames", len(out))
for b in ["%d-%d" % x for x in BANDS] + [">=350"]:
    S = [x for x in out if (b == ">=350" and x["h"] >= 350) or (b != ">=350" and band(x["h"]) == b)]
    Ep = np.array([x["tp"] - x["T"] for x in S]); E3 = np.array([x["t3"] - x["T"] for x in S])
    print("  %-10s n %3d | planar x %.2f y %.2f | GLO-30 3D x %.2f y %.2f deg" % (b, len(S), rsd(Ep[:, 0]), rsd(Ep[:, 1]), rsd(E3[:, 0]), rsd(E3[:, 1])))
for lo_, hi_ in ((0, 5), (5, 10), (10, 1e9)):
    S = [x for x in out if x["h"] >= 350 and lo_ <= x["rel"] < hi_]
    if len(S) < 10: continue
    Ep = np.array([x["tp"] - x["T"] for x in S]); E3 = np.array([x["t3"] - x["T"] for x in S])
    print("  relief %g-%g m, >= 350 m, n %3d | planar x %.2f y %.2f | 3D x %.2f y %.2f" % (lo_, hi_, len(S), rsd(Ep[:, 0]), rsd(Ep[:, 1]), rsd(E3[:, 0]), rsd(E3[:, 1])))
# fusion score with each estimate (dumps, answered frames), band weight 0.5 / 0.25
for key in ("tp", "t3"):
    for wfun, nm in ((lambda h: 0.25, "w 0.25"), (lambda h: 0.5 if h >= 350 else 0.25, "band 0.5/0.25")):
        tot = 0; n = 0; byb = collections.Counter(); nb = collections.Counter()
        for x in out:
            r = TA.get(x["name"])
            if r is None: continue
            d = x[key] if np.hypot(*x[key]) <= 3 else np.zeros(2)
            p = pts(err_m(r, wfun(x["h"]) * d), r["s"]); tot += p; n += 1; byb[band(x["h"])] += p; nb[band(x["h"])] += 1
        print("  fusion %-3s %-14s acc %.4f %s" % (key, nm, tot / (10.0 * n), {b: round(byb[b] / (10.0 * nb[b]), 3) for b in sorted(nb)}))
