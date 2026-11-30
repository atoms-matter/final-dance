"""pilot_read.py ASIS.jsonl FLIP.jsonl: checked share by the pre-registered rule (ratio >= 1.2 AND within 5 px of the block's median shift over ratio>=1.2 frames)."""
import json, sys, collections, numpy as np
def rd(p):
    R = [json.loads(l) for l in open(p)]
    ok = [r for r in R if "skip" not in r]
    med = {}
    for s in {r["site"] for r in ok}:
        q = [r for r in ok if r["site"] == s and r["ratio"] >= 1.2]
        if q: med[s] = (np.median([r["du"] for r in q]), np.median([r["dv"] for r in q]), len(q))
    chk = [r for r in ok if r["ratio"] >= 1.2 and r["site"] in med and np.hypot(r["du"] - med[r["site"]][0], r["dv"] - med[r["site"]][1]) <= 5]
    sk = collections.Counter(r["skip"].split(":")[0] for r in R if "skip" in r)
    print("%s: frames %d, measured %d, skipped %s | ratio>=1.2: %d | CHECKED %d (%.1f%%)" % (p, len(R), len(ok), dict(sk), sum(r["ratio"] >= 1.2 for r in ok), len(chk), 100 * len(chk) / max(len(R), 1)))
    for s, (u, v, n) in sorted(med.items()):
        c = [r for r in chk if r["site"] == s]; g = np.median([r["g"] for r in ok if r["site"] == s])
        print("   block %-16s ratio>=1.2 %3d checked %3d | median shift du %+.2f dv %+.2f px (E %+.2f N %+.2f m at g %.2f)" % (s, n, len(c), u, v, u * g, -v * g, g))
    if chk:
        print("   checked: ratio median %.2f | rot %s | scale %s | |shift - block| median %.2f px" % (np.median([r["ratio"] for r in chk]), dict(collections.Counter(r["rot"] for r in chk)), dict(collections.Counter(r["scale"] for r in chk)),
              np.median([np.hypot(r["du"] - med[r["site"]][0], r["dv"] - med[r["site"]][1]) for r in chk])))
    return len(chk) / max(len(R), 1)
a = rd(sys.argv[1]); b = rd(sys.argv[2])
print("PILOT checked share as built %.3f vs yaw+180 %.3f -> %s" % (a, b, "PASS" if a >= 0.10 and b < 0.5 * a else "FAIL"))
