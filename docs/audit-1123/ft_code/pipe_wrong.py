"""Pipeline answers of one tag: per group, inliers of wrong (-20) vs right answers by stage, and what a higher accept bar k x thr would do (answers below the bar become 'no answer', 0 points;
optimistic: a rejected frame might have been answered right by a later stage).  pipe_wrong.py TAG thr"""
import glob, json, sys
import numpy as np
import pipe_report as PR
tag, thr = sys.argv[1], float(sys.argv[2])
for g, ss in PR.G.items():
    X = [x for s in ss for f in glob.glob(PR.B + "%s/%s_exact.jsonl" % (tag, s)) for x in map(json.loads, open(f))]
    if not X:
        continue
    def inl(x):
        a = ((x.get("debug") or {}).get("fine") or {}).get("answer") or {}
        return a.get("inliers", -1), a.get("stage", "-")
    W = [inl(x) for x in X if x.get("points") == -20]; Rr = [inl(x) for x in X if (x.get("points") or 0) > 0]
    print("%-15s wrong %d: %s" % (g, len(W), sorted(W)[:20]))
    for k in (1.0, 1.25, 1.5, 2.0):
        p = np.array([0 if 0 <= inl(x)[0] < k * thr and inl(x)[1] in ("top5", "fallback", "centre", "regsd", "two_pass", "verify") else (x.get("points") or 0) for x in X], float)
        lost = sum(1 for x in X if (x.get("points") or 0) > 0 and 0 <= inl(x)[0] < k * thr and inl(x)[1] in ("top5", "fallback", "centre", "regsd", "two_pass", "verify"))
        print("   bar x%.2f: accuracy %.3f (right answers lost %d)" % (k, p.mean() / 10, lost))
