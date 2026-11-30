"""Paired pipeline comparison of configs against a reference on the same frames (contest points / 10 per frame; truth = the set's metadata, i.e. _tc / _s0 corrected).
Per set: mean points of each config and the paired difference to REF with a frame bootstrap 95 % CI; pooled over HyTES dev sets (bootstrap over frames within sets) and per group.
Also: share of frames whose answer position differs from REF (proves a switch was applied), and error-status frames.
  pipe_cmp.py REF TAG ... [--sets s1,s2]"""
import json, os, sys
import numpy as np
R = "/scratch/yashm.iitp/full_v/eval/results/"
args = sys.argv[1:]; sets = None
if "--sets" in args:
    i = args.index("--sets"); sets = args[i + 1].split(","); args = args[:i] + args[i + 2:]
ref, tags = args[0], args[1:]
def load(t, s):
    f = R + "hif_p_%s/%s_exact.jsonl" % (t, s)
    return {x["filename"]: x for x in map(json.loads, open(f))} if os.path.exists(f) else None
S = sets or sorted(f[:-12] for f in os.listdir(R + "hif_p_" + ref) if f.endswith("_exact.jsonl"))
rng = np.random.default_rng(0)
def pos(x):
    a = (((x.get("debug") or {}).get("fine") or {}).get("answer") or {}); p = a.get(a.get("used") or "ray") or {}
    return (round(p.get("lat", 0), 7), round(p.get("lon", 0), 7))
pool = {t: [] for t in tags}
print("%-40s %5s %8s" % ("set", "n", ref[:8]) + "".join("%30s" % t[:28] for t in tags))
for s in S:
    r = load(ref, s); line = "%-40s %5d %8.3f" % (s[:40], len(r), np.mean([(x.get("points") or 0) / 10 for x in r.values()]))
    for t in tags:
        d = load(t, s)
        if d is None:
            line += "%30s" % "-"; continue
        k = sorted(set(d) & set(r)); a = np.array([(d[x].get("points") or 0) / 10 for x in k]); b = np.array([(r[x].get("points") or 0) / 10 for x in k])
        diff = np.mean([pos(d[x]) != pos(r[x]) for x in k]); err = sum(d[x].get("status") == "error" for x in k)
        bs = [(a[i] - b[i]).mean() for i in [rng.integers(0, len(k), len(k)) for _ in range(500)]]
        line += "%8.3f %+.3f±%.3f d%3.0f%%%s" % (a.mean(), a.mean() - b.mean(), 1.96 * np.std(bs), 100 * diff, " E%d" % err if err else "  ")
        pool[t].append((s, a, b))
    print(line)
for grp, sel in (("HyTES dev (all non-tuav/P4)", lambda s: not s.startswith(("tuav", "P4"))), ("tuav_val + P4_val300", lambda s: s.startswith(("tuav", "P4")))):
    line = "%-54s" % ("POOLED " + grp)
    for t in tags:
        P = [(a, b) for s, a, b in pool[t] if sel(s)]
        if not P:
            line += "%30s" % "-"; continue
        A = np.concatenate([a for a, b in P]); B = np.concatenate([b for a, b in P])
        bs = [np.mean(np.concatenate([(a - b)[rng.integers(0, len(a), len(a))] for a, b in P])) for _ in range(500)]
        line += "%8.3f %+.3f±%.3f n%-5d" % (A.mean(), A.mean() - B.mean(), 1.96 * np.std(bs), len(A))
    print(line)
