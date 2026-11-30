"""Offline cascade from two pipeline runs over the same frames: answer = A's if A's answer passes the rule, else B's. Points per frame / 10 (wrong answers).
Rules for 'A passes': stage in the accepted fine stages (top5, regsd, two_pass, verify, centre, fallback) i.e. not last_answer / fallback_guess / no match.
  cascade.py TAG_A TAG_B [MODE]"""
import glob, json, os, sys
import numpy as np
import pipe_report as PR
A, B = sys.argv[1], sys.argv[2]; mode = sys.argv[3] if len(sys.argv) > 3 else "exact"
OK = {"top5", "regsd", "two_pass", "verify", "centre", "fallback"}
def load(t, s):
    return {x["filename"]: x for f in glob.glob(PR.B + "%s/%s_%s.jsonl" % (t, s, mode)) for x in map(json.loads, open(f))}
def stage(x):
    return (((x.get("debug") or {}).get("fine") or {}).get("answer") or {}).get("stage")
line = "%-30s" % ("%s -> %s" % (A.replace("hif_p_", "").replace("hif_", ""), B.replace("hif_p_", "").replace("hif_", "")))
for g, ss in PR.G.items():
    P, W, n = [], 0, 0
    for s in ss:
        a, b = load(A, s), load(B, s)
        for k in a:
            if k not in b:
                continue
            x = a[k] if (stage(a[k]) in OK and a[k].get("status") == "match") else b[k]
            p = x.get("points") or 0; P.append(p); W += p == -20
    line += "%-20s" % ("%.3f (%d) n%d" % (np.mean(P) / 10, W, len(P)) if P else "-")
print(line)
