"""Abstention layer test (report): run WITH final_rules vs run WITHOUT, same frames.
(1) identity: on frames where no rule fired (no veto, no rescue) the answer must be the same in both runs (the abstain hook only logs);
(2) every rescue / veto with the error and points it produced; (3) per set: frames, score (points / 10), answered, wrong.
  abst_cmp.py TAG_WITHOUT TAG_WITH [sets]"""
import json, math, sys
R = "/scratch/yashm.iitp/full_v/eval/results/"
a, b = sys.argv[1], sys.argv[2]
sets = sys.argv[3].split(",") if len(sys.argv) > 3 else ["hif_d1truth", "d1raw"]


def load(t, s):
    return {x["filename"]: x for x in map(json.loads, open(R + "hif_p_%s/%s_exact.jsonl" % (t, s)))}


for s in sets:
    A, B = load(a, s), load(b, s)
    common = sorted(set(A) & set(B))
    same = diff = 0; ev = []
    for fn in common:
        x, y = A[fn], B[fn]
        info = (y.get("debug") or {}).get("final_rules") or {}
        err = (y.get("debug") or {}).get("final_rules_err")
        fired = bool(info.get("rescue") or info.get("veto"))
        if fired or err:
            ev.append((fn[-34:], "rescue" if info.get("rescue") else ("veto " + str(info.get("veto")) if info.get("veto") else "ERR " + str(err)),
                       info.get("score"), x["status"], x.get("points"), y["status"], y.get("points"), None if y.get("err_m") is None else round(y["err_m"], 1)))
        else:
            sm = x["status"] == y["status"] and (x["status"] != "match" or (x.get("err_m") is not None and y.get("err_m") is not None and abs(x["err_m"] - y["err_m"]) < 0.5))
            same += sm; diff += not sm
    sc = lambda D: (sum((D[f].get("points") or 0) for f in common) / len(common) / 10, sum(D[f]["status"] == "match" for f in common), sum(D[f].get("points") == -20 for f in common))
    print("%s: frames %d (without %d, with %d) | identity on frames with no rule fired: %d same, %d differ" % (s, len(common), len(A), len(B), same, diff))
    for nm, D in (("without", A), ("with", B)):
        v = sc(D); print("   %-8s score %.4f  answered %d  wrong %d" % (nm, *v))
    for e in ev:
        print("   %s %s score %s | without %s %s -> with %s %s err_m %s" % e)
