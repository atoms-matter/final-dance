"""Diagnosis: a constant camera-mount angle (boresight) in body frame, fitted on one half of a set's frames and applied to the other half (2-fold, 20 random splits).
Correction of a placement: subtract h * tan(angle) along the body axes. Reports within-1-sigma and points of the true-crop placements before / after (held-out halves only)."""
import csv, glob, json, math, sys
import numpy as np
B = "/scratch/yashm.iitp/full_v/eval/"
tag, s = sys.argv[1], sys.argv[2]
M = {r["filename"]: r for r in csv.DictReader(open(B + "sets/%s/metadata.csv" % s))}; R = []
for f in glob.glob(B + "results/%s/%s_exact.jsonl" % (tag, s)) or glob.glob(B + "results/%s/parts/%s_exact.*.jsonl" % (tag, s)):
    for x in map(json.loads, open(f)):
        r = M[x["filename"]]; la, lo, alt, fx = float(r["lat_gtruth"]), float(r["lon_gtruth"]), float(r["alt"]), float(r["cam_fx"])
        C = [c for c in (((x.get("debug") or {}).get("fine") or {}).get("candidates") or []) if c.get("ok") and "lat" in c]
        if not C: continue
        c = max(C, key=lambda c: c["inliers"]); de = (c["lon"] - lo) * 111320.0 * math.cos(math.radians(la)); dn = (c["lat"] - la) * 111320.0
        y = math.radians(float(r["yaw"])); R.append((de, dn, alt, math.hypot(8.0, 3.0 * alt / fx), y))
A = np.array(R); de, dn, h, sg, y = A.T
fwd = de * np.sin(y) + dn * np.cos(y); rt = de * np.cos(y) - dn * np.sin(y)
def pts(e, s): return np.where(e <= s, 10, np.where(e <= 2 * s, 6, np.where(e <= 4 * s, 3, np.where(e <= 8 * s, 0, -20)))).mean()
rng = np.random.default_rng(0); b0, b1, a0, a1 = [], [], [], []
for _ in range(20):
    m = rng.random(len(A)) < 0.5
    for tr, te in ((m, ~m), (~m, m)):
        ok = tr & (np.hypot(de, dn) <= 4 * sg) & (h >= 150)
        af = np.median(fwd[ok] / h[ok]); ar = np.median(rt[ok] / h[ok])
        f2, r2 = fwd[te] - af * h[te], rt[te] - ar * h[te]; e0 = np.hypot(de[te], dn[te]); e1 = np.hypot(f2, r2)
        b0.append((e0 <= sg[te]).mean()); a0.append((e1 <= sg[te]).mean()); b1.append(pts(e0, sg[te])); a1.append(pts(e1, sg[te]))
print("%-18s %-24s n %d | held-out within 1 sigma %.3f -> %.3f | points per frame (true crop, accept all) %.2f -> %.2f | angle fwd %.2f right %.2f deg (all frames)" % (
    tag, s, len(A), np.mean(b0), np.mean(a0), np.mean(b1), np.mean(a1), math.degrees(math.atan(np.median(fwd[h >= 150] / h[h >= 150]))), math.degrees(math.atan(np.median(rt[h >= 150] / h[h >= 150])))))
