"""Fix candidate for the DEM-mismatch failure (23 Nov): use the 3D (GLO-30) tilt only when the terrain heights explain the image at least as well as a
plane, i.e. reprojection rms(3D) <= rms(planar); otherwise the planar tilt. Physics: real relief shows as parallax that the 3D model removes; a DEM that
disagrees with the surface adds residual. Replay on dev2 / d1 dumps (no-harm check); the decisive test is the live DEM-mismatch stress set."""
import json, math, sys, collections
import cv2, numpy as np
sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/ft_code/audit_data")
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]; band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
S_T = {"0-350": 1.70, "350-1000": 0.77, "1000-1500": 0.75, "1500-3100": 0.89}; CAL = {"0-350": 94.70, "350-1000": 15.36, "1000-1500": 5.406, "1500-3100": 5.736}
def rotc(dx, dy): return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]
def err(r, d):
    v = (np.array(r["R"]) @ rotc(*d))[:, 2]; ne = r["h"] * v[:2] / v[2]
    lat = r["glat"] - ne[0] / 111320.0; lon = r["glon"] - ne[1] / (111320.0 * math.cos(math.radians(r["glat"])))
    return math.hypot((lat - r["tl"]) * 111320.0, (lon - r["tn"]) * 111320.0 * math.cos(math.radians(r["tl"])))
for S in sys.argv[1:]:
    REC = {r["name"]: r for r in json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/pr_%s_rec.json" % S))}
    RES = json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/pr_%s_resid.json" % S))
    rows = []
    for q in RES:
        r = REC.get(q["name"])
        if r is None: continue
        img = np.array(q["img"]); K = np.array(q["K"]); la, lo = np.array(q["lat"]), np.array(q["lon"]); la0, lo0 = la.mean(), lo.mean()
        n = (la - la0) * 111320.0; e = (lo - lo0) * 111320.0 * math.cos(math.radians(la0)); dz = np.array(q["dz"])
        o0 = np.c_[n, e, np.zeros_like(n)]; o3 = np.c_[n, e, -(dz - np.median(dz))]
        ok, rvs, tvs, _ = cv2.solvePnPGeneric(o0, img, K, None, flags=cv2.SOLVEPNP_IPPE); best = None
        for rv, tv in zip(rvs or [], tvs or []):
            rv2, tv2 = cv2.solvePnPRefineLM(o0, img, K, None, rv.copy(), tv.copy()); Rw, _ = cv2.Rodrigues(rv2)
            if (-Rw.T @ tv2.ravel())[2] >= 0: continue
            pr, _ = cv2.projectPoints(o0, rv2, tv2, K, None); rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
            if best is None or rep < best[0]: best = (rep, rv2, tv2)
        if best is None: continue
        ok3, rv3, tv3 = cv2.solvePnP(o3, img, K, None, best[1].copy(), best[2].copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        pr3, _ = cv2.projectPoints(o3, rv3, tv3, K, None); rep3 = float(np.sqrt(np.mean(np.sum((pr3.reshape(-1, 2) - img) ** 2, 1))))
        rows.append((r, best[0], rep3))
    gate = lambda d: np.hypot(*d) <= 3.0
    def w(r): b = band(r["h"]); return S_T[b] ** 2 / (S_T[b] ** 2 + CAL[b] * r["var3"]) if np.isfinite(r["var3"]) else 0.0
    ch = {"shipped (planar w 0.25)": lambda r, rp, r3: 0.25 * np.array(r["est"]["planar"]) if gate(r["est"]["planar"]) else np.zeros(2),
          "adopted (3D, per-frame w)": lambda r, rp, r3: w(r) * np.array(r["est"]["dem3d"]) if gate(r["est"]["dem3d"]) else np.zeros(2),
          "fix (3D only if rms3 <= rms planar)": lambda r, rp, r3: w(r) * np.array(r["est"]["dem3d" if r3 <= rp else "planar"]) if gate(r["est"]["dem3d" if r3 <= rp else "planar"]) else np.zeros(2)}
    print("%s: frames %d | 3D chosen by the fix: %.0f %% | rms planar median %.2f px, 3D %.2f px" % (S, len(rows), 100 * np.mean([r3 <= rp for _, rp, r3 in rows]), np.median([rp for _, rp, _ in rows]), np.median([r3 for _, _, r3 in rows])))
    base = None
    for nm, f in ch.items():
        P = [pts(err(r, f(r, rp, r3)), r["s"]) for r, rp, r3 in rows]; a = sum(P) / (10.0 * len(P))
        base = a if base is None else base
        print("   %-38s acc %.4f (%+.4f)" % (nm, a, a - base))
