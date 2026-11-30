"""Table of every run's val.jsonl under FT/runs and the checkpoint RULE.txt picks. usage: report.py [FT]"""
import glob, json, os, sys
FT = sys.argv[1] if len(sys.argv) > 1 else os.environ["HIF_FT"]
R = {os.path.basename(os.path.dirname(f)): [json.loads(l) for l in open(f)] for f in sorted(glob.glob(FT + "/runs/*/val.jsonl"))}
base = {}
for name, v in R.items():
    if v:
        base[name] = v[0]
print("%-16s %5s | %3s %6s %4s | %7s %6s %5s | %6s %6s %6s %6s | %3s %5s %6s" % ("run", "step", "T", "impp99", "max", "correct", "passT", "inl", "<1000", ">=1000", "good", "roma", "tT", "tp99", "tcorr"))
cands = []
for name, v in R.items():
    b = base[name]
    for o in v:
        h, t = o["hif"], o.get("tuav") or {}
        adm = o["step"] > 0 and h["imp_p99"] <= b["hif"]["imp_p99"] and (not t or (t["imp_p99"] <= b["tuav"]["imp_p99"] and t["correct"] >= b["tuav"]["correct"] - 0.01))
        c = lambda k: (h.get(k) or {}).get("correct", float("nan"))
        print("%-16s %5d | %3d %6.0f %4d | %7.3f %6.3f %5.0f | %6.3f %6.3f %6.3f %6.3f | %3s %5s %6s %s" % (name, o["step"], h["T"], h["imp_p99"], h["imp_max"], h["pos"]["correct"], h["pos"]["passT"], h["pos"]["median_inl"],
              c("pos_lt1000"), c("pos_ge1000"), c("pos_good"), c("pos_roma"), t.get("T", "-"), ("%.0f" % t["imp_p99"]) if t else "-", ("%.3f" % t["correct"]) if t else "-", "adm" if adm else ""))
        if adm:
            cands.append((-h["pos"]["correct"], h["imp_p99"], o["step"], name))
if cands:
    c = sorted(cands)[0]; print("\nRULE picks: %s step %d (HIF val correct %.3f)" % (c[3], c[2], -c[0]))
else:
    print("\nRULE: no admissible checkpoint")
