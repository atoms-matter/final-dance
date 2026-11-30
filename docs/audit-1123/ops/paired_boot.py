"""Paired arm-vs-base comparison on d1 / dev2 rows (21 Nov): delta accuracy with a 95 % bootstrap CI (frames resampled within 1 km truth cells, 2,000 draws),
per-altitude bands, wrong answers (new / removed). usage: paired_boot.py SCORE_META ARM_ROWS BASE_ROWS"""
import csv, json, math, sys
import numpy as np
M = {r["filename"]: r for r in csv.DictReader(open(sys.argv[1]))}
def sig(f): m = M[f]; return math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))
def pts(x, f):
    if x.get("status") != "match" or x.get("err_m") is None: return 0
    e = float(x["err_m"]); s = sig(f)
    return 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def load(p): return {json.loads(l)["filename"]: json.loads(l) for l in open(p) if l.strip()}
A, B = load(sys.argv[2]), load(sys.argv[3]); F = sorted(set(A) & set(B) & set(M))
d = np.array([pts(A[f], f) - pts(B[f], f) for f in F]) / 10.0
cell = np.array([hash((int(float(M[f]["lat_gtruth"]) * 111.32), int(float(M[f]["lon_gtruth"]) * 111.32 * math.cos(math.radians(float(M[f]["lat_gtruth"])))))) for f in F])
cs = np.unique(cell); idx = {c: np.flatnonzero(cell == c) for c in cs}; g = np.random.default_rng(0); bs = []
for _ in range(2000):
    pick = g.choice(cs, len(cs)); ii = np.concatenate([idx[c] for c in pick]); bs.append(d[ii].mean())
lo, hi = np.percentile(bs, [2.5, 97.5])
wa = {f for f in F if pts(A[f], f) == -20}; wb = {f for f in F if pts(B[f], f) == -20}
print("n %d  delta %+.4f  95%% CI [%+.4f, %+.4f]  (%d cells)  better %d worse %d | wrong arm %d base %d new %d removed %d" % (
    len(F), d.mean(), lo, hi, len(cs), (d > 0).sum(), (d < 0).sum(), len(wa), len(wb), len(wa - wb), len(wb - wa)))
for a0, a1 in ((0, 350), (350, 1000), (1000, 1500), (1500, 3100)):
    k = np.array([a0 <= float(M[f]["alt"]) < a1 for f in F])
    if k.any(): print("  %4d-%4d m  n %3d  delta %+.4f" % (a0, a1, k.sum(), d[k].mean()))
