"""Diagnosis: is d1's body-frame lateral error a constant mount angle or does it follow roll / pitch (a convention error)? Regress angle error (error / height) on roll and pitch."""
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
        if math.hypot(de, dn) > 4 * math.hypot(8.0, 3.0 * alt / fx): continue
        y = math.radians(float(r["yaw"])); fwd = de * math.sin(y) + dn * math.cos(y); right = de * math.cos(y) - dn * math.sin(y)
        p = (float(r["pitch"]) + 180) % 360 - 180; ro = (float(r["roll"]) + 180) % 360 - 180
        R.append((math.degrees(math.atan(fwd / alt)), math.degrees(math.atan(right / alt)), p, ro, alt, float(r["yaw"])))
A = np.array(R)
print("n", len(A), "| roll mean %.2f sd %.2f | pitch mean %.2f sd %.2f" % (A[:, 3].mean(), A[:, 3].std(), A[:, 2].mean(), A[:, 2].std()))
X = np.c_[np.ones(len(A)), A[:, 3], A[:, 2]]
for k, nm in ((1, "right angle"), (0, "fwd angle")):
    w = A[:, 4] >= 150   # angles are noisy at low height (matching scatter / height)
    b, *_ = np.linalg.lstsq(X[w], A[w, k], rcond=None)
    print("%-11s (h >= 150 m, n %d) = %+.2f deg %+.3f * roll %+.3f * pitch   | mean %.2f" % (nm, w.sum(), b[0], b[1], b[2], A[w, k].mean()))
# by heading quadrant (a lateral offset that flips with heading = map / truth offset, constant = mount)
for q in range(4):
    m = (A[:, 4] >= 150) & (((A[:, 5] % 360) // 90) == q)
    if m.sum() > 3: print("yaw %3d-%3d n %3d right angle mean %+.2f fwd %+.2f" % (q * 90, q * 90 + 90, m.sum(), A[m, 1].mean(), A[m, 0].mean()))
