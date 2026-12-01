import json, glob, math, sys, csv
import numpy as np
S = sys.argv[1]
M = {r["filename"]: r for r in csv.DictReader(open(sys.argv[2]))}
L = lambda t: {(x := json.loads(l))["filename"]: x for p in glob.glob(f"{S}/{t}/*.jsonl") for l in open(p) if l.strip()}
a, b = L(sys.argv[3]), L(sys.argv[4]); F = sorted(set(a) & set(b) & set(M))
def cell(f):
    m = M[f]; c = math.cos(math.radians(float(m["lat_gtruth"])))
    return int(float(m["lat_gtruth"]) * 111.32), int(float(m["lon_gtruth"]) * 111.32 * c)
def cmp(FF, name):
    D = np.array([(a[f]["points"] - b[f]["points"]) / 10 for f in FF]); idx = {}
    for i, f in enumerate(FF): idx.setdefault(cell(f), []).append(i)
    cs = list(idx); g = np.random.default_rng(0)
    bs = [D[np.concatenate([idx[cs[j]] for j in g.integers(0, len(cs), len(cs))])].mean() for _ in range(4000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    sa = np.mean([a[f]["points"] for f in FF]) / 10; sb = np.mean([b[f]["points"] for f in FF]) / 10
    print("%-11s n %3d  W on %.4f  W off %.4f  delta %+.4f [%+.4f, %+.4f]  better %d worse %d  wrong %d vs %d" % (name, len(FF), sa, sb, D.mean(), lo, hi,
          (D > 0).sum(), (D < 0).sum(), sum(a[f]["points"] == -20 for f in FF), sum(b[f]["points"] == -20 for f in FF)))
cmp(F, "all")
if any(float(M[f]["alt"]) >= 1000 for f in F):
    cmp([f for f in F if float(M[f]["alt"]) < 1000], "below 1 km"); cmp([f for f in F if float(M[f]["alt"]) >= 1000], ">= 1 km")
print("new wrong (W on -20, off not):", [(f[:10], a[f]["why"], b[f]["points"]) for f in F if a[f]["points"] == -20 and b[f]["points"] != -20])
for nm, X in (("W on", a), ("W off", b)):
    w = {}
    for f in F: w[X[f]["why"]] = w.get(X[f]["why"], 0) + 1
    print("paths %-5s" % nm, dict(sorted(w.items(), key=lambda t: -t[1])), " median s %.1f p95 %.1f over30 %d" % (np.median([X[f]["seconds"] for f in F]), np.percentile([X[f]["seconds"] for f in F], 95), sum(X[f]["seconds"] > 30 for f in F)))
