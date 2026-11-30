"""Decision statistic (fixed 22 Nov, user): paired delta of an arm vs the base on the same frames, SPATIAL-CLUSTER bootstrap: clusters = score.py fold() cells
(int(lat*111.32), int(lon*111.32*cos 27.1 deg)), 4,000 resamples of clusters, 95 % percentile CI. CI for the whole set and for "above 1 km" (1000-1500 + >1500 m pooled);
4 altitude bands as description only. Also wrong answers (new / removed).  usage: cluster_boot.py SCORE_META ARM_ROWS BASE_ROWS"""
import csv, json, math, sys
import numpy as np
M = {r["filename"]: r for r in csv.DictReader(open(sys.argv[1]))}
def sig(f): m = M[f]; return math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))
def pts(x, f):
    if x.get("status") != "match" or x.get("err_m") is None: return 0
    e = float(x["err_m"]); s = sig(f)
    return 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def load(p): return {json.loads(l)["filename"]: json.loads(l) for l in open(p) if l.strip()}
def cell(f): m = M[f]; return (int(float(m["lat_gtruth"]) * 111.32), int(float(m["lon_gtruth"]) * 111.32 * math.cos(math.radians(27.1))))
A, B = load(sys.argv[2]), load(sys.argv[3]); F = sorted(set(A) & set(B) & set(M))
d = np.array([pts(A[f], f) - pts(B[f], f) for f in F]) / 10.0; alt = np.array([float(M[f]["alt"]) for f in F]); C = [cell(f) for f in F]
def ci(mask):
    idx = {}
    for i in np.flatnonzero(mask): idx.setdefault(C[i], []).append(i)
    cs = list(idx); g = np.random.default_rng(0); bs = []
    for _ in range(4000):
        pick = g.integers(0, len(cs), len(cs)); ii = np.concatenate([idx[cs[j]] for j in pick]); bs.append(d[ii].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return d[mask].mean(), lo, hi, len(cs), int(mask.sum())
wa = {f for f in F if pts(A[f], f) == -20}; wb = {f for f in F if pts(B[f], f) == -20}
m, lo, hi, nc, n = ci(np.ones(len(F), bool)); print("ALL      n %3d  delta %+.4f  95%% cluster CI [%+.4f, %+.4f]  (%d cells)  better %d worse %d" % (n, m, lo, hi, nc, (d > 0).sum(), (d < 0).sum()))
k = alt >= 1000
if k.any(): m, lo, hi, nc, n = ci(k); print("ABOVE1KM n %3d  delta %+.4f  95%% cluster CI [%+.4f, %+.4f]  (%d cells)" % (n, m, lo, hi, nc))
for a0, a1 in ((0, 350), (350, 1000), (1000, 1500), (1500, 3100)):
    k = (alt >= a0) & (alt < a1)
    if k.any(): print("  band %4d-%4d m  n %3d  delta %+.4f (description only)" % (a0, a1, k.sum(), d[k].mean()))
print("wrong answers: arm %d base %d | new %d %s | removed %d" % (len(wa), len(wb), len(wa - wb), sorted(f[:10] for f in wa - wb), len(wb - wa)))
