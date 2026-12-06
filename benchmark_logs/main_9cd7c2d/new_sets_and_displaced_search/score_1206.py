import json, glob, os, csv, math, collections
import numpy as np
R = "/scratch/yashm.iitp/audit_1121/bench_main_1206"
def load(name):
    rows = {}
    for f in glob.glob(f"{R}/results/{name}/*.jsonl"):
        for l in open(f):
            r = json.loads(l); rows[r["key"]] = r
    return rows
def keys(name): return open(f"{R}/cases/{name}/keys").read().split()
def meta(name): return {r["filename"]: r for r in csv.DictReader(open(json.load(open(f"{R}/cases/{name}/case.json"))["metadata"]))}
print("== POSITIVES (main 9cd7c2d)")
for d in sorted(os.listdir(R + "/cases")):
    if not d.startswith("pos__"): continue
    K = keys(d); X = load(d); v = [X[k] for k in K if k in X]
    if not v: print(d, "no rows"); continue
    p = [r["points"] for r in v]; s = [r["seconds"] for r in v]; M = meta(d)
    alts = [float(M[k].get("alt_true") or M[k]["alt"]) for k in K if k in X]
    print("%-28s n %3d/%3d score %.4f answered %3d wrong %d late %d p50 %.2f p95 %.2f max %.2f alt %.0f-%.0f" % (d[11:], len(v), len(K), sum(p) / 10 / len(v),
          sum(r["error"] is not None for r in v), p.count(-20), sum(x > 30 for x in s), np.median(s), np.quantile(s, .95), max(s), min(alts), max(alts)))
print("== DISPLACED SEARCH (centre 5.5-7.5 km off): answers, wrong (> 8 sigma), leaks (answer within 8 sigma)")
tot = collections.Counter()
for d in sorted(os.listdir(R + "/cases")):
    if not d.startswith("neg__main__"): continue
    nm = d[11:]; K = keys(d); M = meta(d)
    line = "%-52s n %3d" % (nm[:52], len(K))
    for arm in ("main", "s250"):
        X = load(f"neg__{arm}__{nm}")
        if not os.path.isdir(f"{R}/cases/neg__{arm}__{nm}"): line += " | %s -" % arm; continue
        v = [X[k] for k in K if k in X]
        a = sum(r["error"] is not None for r in v); w = sum(r["points"] == -20 for r in v); lk = a - w
        hi = [k for k in K if k in X and float(M[k]["alt"]) >= 1000]
        whi = sum(X[k]["points"] == -20 for k in hi)
        line += " | %s rows %3d answered %2d wrong %2d (>=1km %d) leaks %d" % (arm, len(v), a, w, whi, lk)
        tot[arm, "rows"] += len(v); tot[arm, "wrong"] += w; tot[arm, "answered"] += a; tot[arm, "wrong_hi"] += whi
    print(line)
if tot:
    # paired totals on cases that have both arms
    print("TOTAL", dict(tot))
both = [d[11:] for d in os.listdir(R + "/cases") if d.startswith("neg__s250__")]
pw = collections.Counter()
for nm in both:
    K = keys("neg__main__" + nm); A = load("neg__main__" + nm); B = load("neg__s250__" + nm)
    for k in K:
        if k in A and k in B:
            pw["n"] += 1; pw["main wrong"] += A[k]["points"] == -20; pw["s250 wrong"] += B[k]["points"] == -20
            pw["new wrong (main only)"] += A[k]["points"] == -20 and B[k]["points"] != -20
            pw["removed wrong"] += B[k]["points"] == -20 and A[k]["points"] != -20
print("PAIRED on cases with >=1 km frames:", dict(pw))
