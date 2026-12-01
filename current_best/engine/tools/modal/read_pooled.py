import json, glob, math, sys, csv
import numpy as np
S, a_tag, b_tag = sys.argv[1], sys.argv[2], sys.argv[3]
sets = {"dev2": sys.argv[4], "d1": sys.argv[5]}
D, C, nw = [], [], 0
for s, meta in sets.items():
    M = {r["filename"]: r for r in csv.DictReader(open(meta))}
    L = lambda t: {(x := json.loads(l))["filename"]: x for p in glob.glob(f"{S}/{s}_{t}/*.jsonl") for l in open(p) if l.strip()}
    a, b = L(a_tag), L(b_tag)
    for f in sorted(set(a) & set(b) & set(M)):
        m = M[f]; c = math.cos(math.radians(float(m["lat_gtruth"])))
        D.append((a[f]["points"] - b[f]["points"]) / 10); C.append((s, int(float(m["lat_gtruth"]) * 111.32), int(float(m["lon_gtruth"]) * 111.32 * c)))
        nw += a[f]["points"] == -20 and b[f]["points"] != -20
D = np.array(D); idx = {}
for i, c in enumerate(C): idx.setdefault(c, []).append(i)
cs = list(idx); g = np.random.default_rng(0)
bs = [D[np.concatenate([idx[cs[j]] for j in g.integers(0, len(cs), len(cs))])].mean() for _ in range(4000)]
lo, hi = np.percentile(bs, [2.5, 97.5])
ok = D.mean() > 0 and lo > -0.002 and nw == 0
print("pooled dev2+d1 %s vs %s: n %d delta %+.4f [%+.4f, %+.4f] better %d worse %d new wrong %d -> %s" % (a_tag, b_tag, len(D), D.mean(), lo, hi, (D > 0).sum(), (D < 0).sum(), nw, "PASS" if ok else "FAIL"))
