"""Table for hif_r11.py / r11 training outputs: per checkpoint x variant/fit: T (1 % of hif_val random impostors; tuav_val's own impostors for tuav), correct (2 sigma), +10 (1 sigma),
points per true pair, near-shift impostors above T, and median error of right answers in sigma (precision).  r11_report.py FT [prefix]"""
import glob, json, os, sys
import numpy as np
FT = sys.argv[1]; pre = sys.argv[2] if len(sys.argv) > 2 else "r11_"
M = {os.path.basename(f)[len(pre):-5]: json.load(open(f)) for f in sorted(glob.glob(FT + pre + "*.json"))}


def T_of(neg, k):
    s = np.sort([r[k][0] for r in neg])[::-1]
    return s[int(np.floor(0.01 * len(s)))] + 1


def score(pos, T, k):
    n = np.array([r[k][0] for r in pos], float); e = np.array([r[k][1] for r in pos]); s = np.array([r["sig"] for r in pos])
    acc = n >= T; ok = acc & (e <= 2 * s); ok1 = acc & (e <= s); wrong = acc & (e > 2 * s)
    pts = (10 * ok1 + 6 * (ok & ~ok1) - 20 * wrong).mean()
    return ok.mean(), ok1.mean(), pts, np.median((e / s)[ok]) if ok.any() else np.nan


for name, d in M.items():
    keys = [k for k in d["hif_val"][0] if "/" in k]
    print("\n== %s" % name)
    print("%-20s %4s | %-30s | %-30s | %-30s | near>T | T at 1 %% near-shift: hif corr +10 pts, bench corr pts | good/roma +10" % ("variant", "T", "hif_val corr +10 pts e/sig", "bench", "tuav_val (own T)"))
    for k in keys:
        T = T_of([r for r in d["hif_val"] if r["neg"]], k); TT = T_of([r for r in d["tuav_val"] if r["neg"]], k)
        line = "%-20s %4d |" % (k, T)
        for s, t in (("hif_val", T), ("bench", T), ("tuav_val", TT)):
            a = score([r for r in d[s] if not r["neg"]], t, k); line += " %.3f %.3f %5.2f %.2f |" % a
        nr = np.array([r[k][0] for r in d["near"]]); line += " %.3f |" % (nr >= T).mean()
        TN = T_of(d["near"], k); a = score([r for r in d["hif_val"] if not r["neg"]], TN, k); b = score([r for r in d["bench"] if not r["neg"]], TN, k)
        line += " TN %4d hif %.3f %.3f %5.2f bench %.3f %5.2f |" % (TN, a[0], a[1], a[2], b[0], b[2])
        for lab in ("good", "roma"):
            P = [r for r in d["hif_val"] if not r["neg"] and r.get("lab") == lab]
            if P:
                line += " %.3f" % score(P, T, k)[1]
        print(line)
