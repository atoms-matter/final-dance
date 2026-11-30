"""Stage 1 check 2: an exhaustive run's answers equal the reference (non-logging) run's on the same frames (status, why, points, error to 1 cm).
  exh_check.py EXH_TAG REF_TAG"""
import json, os, sys
R = "/scratch/yashm.iitp/full_v/eval/results/"
a, b = sys.argv[1], sys.argv[2]
tot = same = 0
for f in sorted(os.listdir(R + "hif_p_" + a)):
    if not f.endswith("_exact.jsonl"):
        continue
    X = {x["filename"]: x for x in map(json.loads, open(R + "hif_p_%s/%s" % (a, f)))}
    Y = {x["filename"]: x for x in map(json.loads, open(R + "hif_p_%s/%s" % (b, f)))}
    n = s = 0
    for k, x in X.items():
        y = Y[k]; n += 1
        ok = x["status"] == y["status"] and x["why"] == y["why"] and x["points"] == y["points"] and ((x["err_m"] is None) == (y["err_m"] is None)) and (x["err_m"] is None or abs(x["err_m"] - y["err_m"]) < 0.01)
        s += ok
        if not ok:
            print("  DIFF", f[:30], k[-14:], (x["status"], x["why"], x["points"], x["err_m"], round(x["seconds"], 1)), (y["status"], y["why"], y["points"], y["err_m"], round(y["seconds"], 1)))
    print("%-45s %4d frames, identical %4d" % (f[:-12], n, s)); tot += n; same += s
print("ALL %d frames, identical %d (%.1f%%)" % (tot, same, 100 * same / max(tot, 1)))
