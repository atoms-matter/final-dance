"""boson_thin.py OUT.csv: greedy near-duplicate thinning of the boson_real TRAIN frames (rule 22 Nov 14:30: a frame is dropped if its footprint overlaps
a kept frame by > 70 %). Footprint = axis-aligned square of side = mean of the nadir footprint's width / height (320 x 256 px at agl / fx), centred on the truth;
overlap = intersection / footprint area (same-size squares, heading ignored: approximate, conservative for crossing headings). Writes the kept filenames."""
import csv, sys, math, numpy as np
MS = "/scratch/yashm.iitp/Merged-Split/"
rows = [r for r in csv.DictReader(open(MS + "metadata_train.csv")) if r["source"] == "boson_real"]
lat0 = np.mean([float(r["lat_gtruth"]) for r in rows])
E = np.array([float(r["lon_gtruth"]) * 111320 * math.cos(math.radians(lat0)) for r in rows]); N = np.array([float(r["lat_gtruth"]) * 110540 for r in rows])
S = np.array([float(r["alt"]) / float(r["cam_fx"]) * 288.0 for r in rows])
order = np.argsort([r["filename"] for r in rows]); kept = []
from scipy.spatial import cKDTree
pts = []; tree = None; cnt = 0
for i in order:
    ok = True
    if kept:
        if tree is None or cnt % 200 == 0:
            tree = cKDTree(np.c_[E[kept], N[kept]])
        for j in tree.query_ball_point([E[i], N[i]], r=S[i]):
            k = kept[j]; s = min(S[i], S[k])
            ox = max(0.0, s - abs(E[i] - E[k])); oy = max(0.0, s - abs(N[i] - N[k]))
            if ox * oy / (S[i] ** 2) > 0.7: ok = False; break
        if ok:   # also check the not-yet-indexed recent kept frames
            for k in kept[len(tree.data):]:
                s = min(S[i], S[k]); ox = max(0.0, s - abs(E[i] - E[k])); oy = max(0.0, s - abs(N[i] - N[k]))
                if ox * oy / (S[i] ** 2) > 0.7: ok = False; break
    if ok: kept.append(i); cnt += 1
print("boson train frames %d -> kept after thinning %d (%.1f%%) | footprint side median %.0f m" % (len(rows), len(kept), 100 * len(kept) / len(rows), np.median(S)))
with open(sys.argv[1], "w") as f:
    f.write("filename\n" + "\n".join(rows[k]["filename"] for k in kept) + "\n")
