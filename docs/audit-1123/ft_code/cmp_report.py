"""Table for round 10 (hif_cmp.py outputs): per matcher x fit, per set: T (1 % random impostors), correct (2 sigma), +10 rate (1 sigma), points per true pair,
near-shift impostors above T, by altitude band; then where RoMa wins against each LoFTR variant."""
import glob, json, os, sys
import numpy as np
FT = sys.argv[1]
M = {os.path.basename(f)[4:-5]: json.load(open(f)) for f in sorted(glob.glob(FT + "cmp_*.json"))}


def T_of(neg, fit):
    s = np.sort([r[fit][0] for r in neg])[::-1]
    return s[int(np.floor(0.01 * len(s)))] + 1


def score(pos, T, fit):
    n = np.array([r[fit][0] for r in pos], float); e = np.array([r[fit][1] for r in pos]); s = np.array([r["sig"] for r in pos])
    acc = n >= T; ok = acc & (e <= 2 * s); ok1 = acc & (e <= s); wrong = acc & (e > 2 * s)
    return ok, ok1, wrong, (10 * ok1 + 6 * (ok & ~ok1) - 20 * wrong).mean() if len(pos) else np.nan


rows = []
for name, d in M.items():
    for fit in ("homog", "sim"):
        negH = [r for r in d["hif_val"] if r["neg"]]; T = T_of(negH, fit)
        negT = [r for r in d["tuav_val"] if r["neg"]]; TT = T_of(negT, fit)
        line = "%-9s %-5s T %4d |" % (name, fit, T)
        for k, TT_ in (("hif_val", T), ("bench", T), ("tuav_val", TT)):
            pos = [r for r in d[k] if not r["neg"]]; ok, ok1, w, pts = score(pos, TT_, fit)
            line += " %s corr %.3f +10 %.3f wrong %.3f pts %.2f |" % (k, ok.mean(), ok1.mean(), w.mean(), pts)
        nr = np.array([r[fit][0] for r in d["near"]]); line += " near-shift above T %.3f (p99 %d)" % ((nr >= T).mean(), np.percentile(nr, 99))
        if fit == "homog":
            line += " | %.0f ms" % d["ms_per_pair"]
        print(line)
print("\nBy altitude band, homography fit, correct (points per true pair), true pairs of hif_val + bench + tuav_val:")
bands = [(0, 150), (150, 500), (500, 1000), (1000, 2000), (2000, 4000)]
print("%-9s " % "" + " ".join("%14s" % ("%d-%d m" % b) for b in bands))
for name, d in M.items():
    T = T_of([r for r in d["hif_val"] if r["neg"]], "homog"); TT = T_of([r for r in d["tuav_val"] if r["neg"]], "homog")
    pos = [(r, T) for k in ("hif_val", "bench") for r in d[k] if not r["neg"]] + [(r, TT) for r in d["tuav_val"] if not r["neg"]]
    cells = []
    for lo, hi in bands:
        S = [(r, t) for r, t in pos if lo <= r["h"] < hi]
        if not S:
            cells.append("%14s" % "-"); continue
        ok = np.array([r["homog"][0] >= t and r["homog"][1] <= 2 * r["sig"] for r, t in S]); cells.append("%8.3f n%-4d" % (ok.mean(), len(S)))
    print("%-9s " % name + " ".join(cells))
if "roma" in M:
    print("\nWhere RoMa is right and the LoFTR variant is not (same true pairs, each at its own T, homography):")
    R = M["roma"]; TR = {k: T_of([r for r in R[x] if r["neg"]], "homog") for k, x in (("hif_val", "hif_val"), ("bench", "hif_val"), ("tuav_val", "tuav_val"))}
    for name, d in M.items():
        if name == "roma":
            continue
        TL = {k: T_of([r for r in d[x] if r["neg"]], "homog") for k, x in (("hif_val", "hif_val"), ("bench", "hif_val"), ("tuav_val", "tuav_val"))}
        line = "%-9s" % name
        for k in ("hif_val", "bench", "tuav_val"):
            a = [r for r in R[k] if not r["neg"]]; b = [r for r in d[k] if not r["neg"]]
            ra = np.array([r["homog"][0] >= TR[k] and r["homog"][1] <= 2 * r["sig"] for r in a]); rb = np.array([r["homog"][0] >= TL[k] and r["homog"][1] <= 2 * r["sig"] for r in b])
            line += " | %s RoMa-only %d, LoFTR-only %d (of %d)" % (k, (ra & ~rb).sum(), (rb & ~ra).sum(), len(a))
            if k != "tuav_val":
                lo = [r for r, x, y in zip(a, ra, rb) if x and not y]
                if lo:
                    line += " [RoMa-only: median alt %.0f m, roma-labelled %.0f %%]" % (np.median([r["h"] for r in lo]), 100 * np.mean([r.get("lab") == "roma" for r in lo]))
        print(line)
