"""Validation checks 2 and 3 for g20_tiltpf (23 Nov), replay on the dumps (pr_<set>_rec.json).
Check 2: the per-frame weight constants (cal, s_imu per band) fitted on 4 spatial folds of dev2, the 5th scored; vs the in-sample constants.
Check 3: aligned camera: the mount constant (mean dtruth of the other folds) applied first; previous chain = planar tilt, w 0.25; new = 3D tilt,
per-frame weight with the ADOPTED constants. Rule: new >= previous - 0.01 on each set."""
import json, math, sys, collections
import cv2, numpy as np
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]; BN = ["%d-%d" % b for b in BANDS]; band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
ADOPT_S = {"0-350": 1.70, "350-1000": 0.77, "1000-1500": 0.75, "1500-3100": 0.89}
ADOPT_C = {"0-350": 94.70, "350-1000": 15.36, "1000-1500": 5.406, "1500-3100": 5.736}
def rotc(dx, dy): return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]
def err(r, d):
    v = (np.array(r["R"]) @ rotc(*d))[:, 2]; ne = r["h"] * v[:2] / v[2]
    lat = r["glat"] - ne[0] / 111320.0; lon = r["glon"] - ne[1] / (111320.0 * math.cos(math.radians(r["glat"])))
    return math.hypot((lat - r["tl"]) * 111320.0, (lon - r["tn"]) * 111320.0 * math.cos(math.radians(r["tl"])))
D = {s: json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/pr_%s_rec.json" % s)) for s in ("dev2", "d1")}
gate = lambda d: np.hypot(*d) <= 3.0
def fit(R):
    S_, C_ = {}, {}
    for b in BN:
        Sb = [r for r in R if band(r["h"]) == b and np.isfinite(r["var3"])]
        T = np.array([r["T"] for r in Sb]); S_[b] = math.sqrt((T ** 2).mean())
        E = np.array([np.array(r["est"]["dem3d"]) - r["T"] for r in Sb]); meas = math.sqrt((rsd(E[:, 0]) ** 2 + rsd(E[:, 1]) ** 2) / 2)
        C_[b] = meas ** 2 / np.median([r["var3"] for r in Sb])
    return S_, C_
def w_pf(r, S_, C_):
    b = band(r["h"]); return S_[b] ** 2 / (S_[b] ** 2 + C_[b] * r["var3"]) if np.isfinite(r["var3"]) else 0.0
def score(R, dfun):
    P = {}; byb = collections.Counter(); nb = collections.Counter()
    for r in R:
        p = pts(err(r, dfun(r)), r["s"]); P[r["name"]] = p; byb[band(r["h"])] += p; nb[band(r["h"])] += 1
    return sum(P.values()) / (10.0 * len(P)), {b: round(byb[b] / (10.0 * nb[b]), 4) for b in BN if nb[b]}, P
ship = lambda r: 0.25 * np.array(r["est"]["planar"]) if gate(r["est"]["planar"]) else np.zeros(2)
# ---------------- check 2 (dev2)
R = D["dev2"]
S_all, C_all = fit(R)
ins = lambda r: w_pf(r, S_all, C_all) * np.array(r["est"]["dem3d"]) if gate(r["est"]["dem3d"]) else np.zeros(2)
FC = {k: fit([r for r in R if r["k"] != k]) for k in range(5)}
cvf = lambda r: w_pf(r, *FC[r["k"]]) * np.array(r["est"]["dem3d"]) if gate(r["est"]["dem3d"]) else np.zeros(2)
a0, b0, P0 = score(R, ship); a1, b1, _ = score(R, ins); a2, b2, P2 = score(R, cvf)
print("CHECK 2 dev2 (%d answered dumped frames): shipped %.4f | in-sample constants %.4f (%+.4f) | 5-fold CV constants %.4f (%+.4f) | CV keeps %.0f %% of the in-sample gain" % (
    len(R), a0, a1, a1 - a0, a2, a2 - a0, 100 * (a2 - a0) / max(a1 - a0, 1e-9)))
for b in BN:
    print("   band %-10s shipped %.4f | in-sample %+.4f | CV %+.4f" % (b, b0[b], b1[b] - b0[b], b2[b] - b0[b]))
hi = [r for r in R if r["h"] >= 1000]
print("   >= 1 km (n %d): in-sample %+.4f | CV %+.4f" % (len(hi), score(hi, ins)[0] - score(hi, ship)[0], score(hi, cvf)[0] - score(hi, ship)[0]))
print("   constants per fold (s_imu / cal): " + "; ".join("k%d %s" % (k, {b: (round(FC[k][0][b], 2), round(FC[k][1][b], 1)) for b in BN}) for k in range(5)))
# ---------------- check 3 (both sets)
for s, R in D.items():
    cfold = {k: np.mean([r["T"] for r in R if r["k"] != k], 0) for k in range(5)}
    prev = lambda r: cfold[r["k"]] + (0.25 * (np.array(r["est"]["planar"]) - cfold[r["k"]]) if gate(r["est"]["planar"]) else 0)
    new = lambda r: cfold[r["k"]] + (w_pf(r, ADOPT_S, ADOPT_C) * (np.array(r["est"]["dem3d"]) - cfold[r["k"]]) if gate(r["est"]["dem3d"]) else 0)
    none = lambda r: cfold[r["k"]]
    ap, bp, Pp = score(R, prev); an, bn, Pn = score(R, new); a_, b_, _ = score(R, none)
    nw = sum(1 for k in Pn if Pn[k] == -20 and Pp[k] != -20)
    print("CHECK 3 %s aligned camera (%d frames): no fusion %.4f | previous (planar w 0.25) %.4f | new (3D, per-frame weight) %.4f -> new - previous %+.4f (rule >= -0.01) | new wrong %d | by band %s" % (
        s, len(R), a_, ap, an, an - ap, nw, {b: round(bn[b] - bp[b], 4) for b in bn}))
