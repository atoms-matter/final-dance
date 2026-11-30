"""SP+LG fallback bar from the pool run's logs, WITHOUT ground truth: impostor windows = candidates whose map spot (coarse q1, UTM) lies > 1 km from
the spot of the frame's answer candidate, on frames answered with >= 322 inliers (confident).
T_L, T_S = 99th percentile of the pooled / SP+LG-only inlier counts on those windows. Bar_S = 145 x T_S / T_L (the same impostor-ratio scaling that
set our LoFTR bars). Prints the bar and the distributions."""
import json, math, sys
import numpy as np

R = [json.loads(l) for l in open(sys.argv[1])]


def d(a, b):
    return math.hypot((a[0] - b[0]) * 111320.0, (a[1] - b[1]) * 111320.0 * math.cos(math.radians(a[0])))


imp_s, imp_l, true_s = [], [], []
n_frames = 0
for r in R:
    f = r["debug"].get("fine") or {}
    a = f.get("answer") if isinstance(f.get("answer"), dict) else None
    q1 = (r["debug"].get("coarse") or {}).get("q1")
    if r["status"] != "match" or not a or a.get("inliers", 0) < 322 or not q1:
        continue
    ai = a["rank"] - 1           # the answer's candidate = tile c<rank-1> = spot q1[rank-1] (UTM metres)
    if ai >= len(q1):
        continue
    n_frames += 1
    for c in f.get("candidates", []):
        i = int(str(c["tile"]).lstrip("c"))
        far = math.hypot(q1[i][0] - q1[ai][0], q1[i][1] - q1[ai][1]) > 1000.0
        if "splg_inl" in c:
            (imp_s if far else true_s).append(c["splg_inl"])
        if far:
            imp_l.append(c["inliers"])
imp_s, imp_l, true_s = map(np.array, (imp_s, imp_l, true_s))
TS, TL = np.percentile(imp_s, 99), np.percentile(imp_l, 99)
print(f"confident frames {n_frames}; impostor windows {len(imp_s)}; SP+LG on near windows: median {np.median(true_s):.0f}")
print(f"impostor inliers: SP+LG p50 {np.median(imp_s):.0f} p99 {TS:.1f} max {imp_s.max()} | pooled p50 {np.median(imp_l):.0f} p99 {TL:.1f} max {imp_l.max()}")
print(f"BAR_S = 145 x {TS:.1f} / {TL:.1f} = {145 * TS / TL:.1f}")
