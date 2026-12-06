import json, glob, os, csv, collections
import numpy as np
R = "/scratch/yashm.iitp/audit_1121/main_9cd7c2d_full19"; C = "/scratch/yashm.iitp/audit_1121/clean_main_06614a5.JWSDQo"
def load(d):
    rows = {}
    for f in sorted(glob.glob(d + "/*.jsonl")):
        for l in open(f): r = json.loads(l); rows[r["key"]] = r
    return rows
def meta(case): return {r["filename"]: r for r in csv.DictReader(open(json.load(open(f"{R}/cases/{case}/case.json"))["metadata"]))}
def row(name, v):
    p = [r["points"] for r in v]; s = [r["seconds"] for r in v]
    return "| %s | %d | %d | %.4f | %d | %d | %d | %.2f | %.2f | %.2f |" % (name, len(v), sum(p), sum(p) / 10 / len(v), sum(r["error"] is not None for r in v), p.count(-20), sum(x > 30 for x in s), np.median(s), np.quantile(s, .95), max(s))
cases = sorted(os.listdir(R + "/results")); D = {c: load(f"{R}/results/{c}") for c in cases}
hy = [c for c in cases if c not in ("d1", "dev2", "P4", "tuav_test")]
print("DATASET"); [print(row(c, list(D[c].values()))) for c in ("d1", "dev2", "P4", "tuav_test")]
print(row("HyTES (all 15 cases)", [r for c in hy for r in D[c].values()]))
print("HYTES"); [print(row(c, list(D[c].values()))) for c in hy]
print("ALT")
allh = [(c, k, r) for c in hy for k, r in D[c].items()]
M = {c: meta(c) for c in hy}
for lo, hi, lab in ((0, 1000, "Below 1 km"), (1000, 2000, "1–2 km"), (2000, 1e9, "At least 2 km")):
    print(row(lab, [r for c, k, r in allh if lo <= float(M[c][k]["alt"]) < hi]))
print("FLIGHTS"); fl = collections.defaultdict(list)
for k, r in D["tuav_test"].items(): fl["_".join(k.split("_")[:3])].append(r)
[print(row(f, v)) for f, v in sorted(fl.items())]
print("BANDS")
for c, lab in (("d1", "d1"), ("dev2", "dev2"), ("P4", "P4"), ("tuav_test", "tuav_test")):
    v = list(D[c].values()); print("| %s | %d | %d | %d | %d | %d | %d |" % (lab, *[sum(r["points"] == b and r["error"] is not None for r in v) for b in (10, 6, 3, 0)], sum(r["error"] is None for r in v), sum(r["points"] == -20 for r in v)))
v = [r for c in hy for r in D[c].values()]
print("| HyTES | %d | %d | %d | %d | %d | %d |" % (*[sum(r["points"] == b and r["error"] is not None for r in v) for b in (10, 6, 3, 0)], sum(r["error"] is None for r in v), sum(r["points"] == -20 for r in v)))
print("GROSS")
for c in cases:
    for k, r in D[c].items():
        if r["points"] == -20: print(c, k, round(r["error"], 1))
print("VS 06614a5")
for c in cases:
    P = load(f"{C}/results/{c}") if os.path.isdir(f"{C}/results/{c}") else {}
    ks = [k for k in D[c] if k in P]
    if ks:
        d = [D[c][k]["points"] - P[k]["points"] for k in ks]
        print("| %s | %.4f | %.4f | %+d | %d / %d |" % (c, sum(P[k]["points"] for k in ks) / 10 / len(ks), sum(D[c][k]["points"] for k in ks) / 10 / len(ks), sum(d), sum(x > 0 for x in d), sum(x < 0 for x in d)))
