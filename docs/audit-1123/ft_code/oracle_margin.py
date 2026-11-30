"""Offline: relational accept scores from all logged candidates of a crop (oracle logs). best = top inliers; second = top inliers among candidates placed > 2 sigma from best.
Scores: inliers (baseline), margin = best - second, ratio = best / (second + 10), and inliers with a ratio veto. T at 1 % of beside-crop wrong placements (pooled), as oracle_score.py.
  oracle_margin.py TAG ..."""
import csv, glob, json, math, sys
import numpy as np
import oracle_score as OS


def frames(tag, st):
    if st not in OS.META:
        OS.META[st] = {r["filename"]: r for r in csv.DictReader(open(OS.B + "sets/%s/metadata.csv" % st))}
    out = []
    for f in glob.glob(OS.B + "results/%s/%s_exact.jsonl" % (tag, st)):
        for x in map(json.loads, open(f)):
            r = OS.META[st][x["filename"]]; la, lo, alt, fx = float(r["lat_gtruth"]), float(r["lon_gtruth"]), float(r["alt"]), float(r["cam_fx"])
            sg = math.hypot(8.0, 3.0 * alt / fx)
            C = [c for c in (((x.get("debug") or {}).get("fine") or {}).get("candidates") or []) if c.get("ok") and "lat" in c]
            if not C:
                out.append((0, 0, float("inf"), sg)); continue
            C.sort(key=lambda c: -c["inliers"]); b = C[0]
            d = lambda c: math.hypot((c["lat"] - b["lat"]) * 111320.0, (c["lon"] - b["lon"]) * 111320.0 * math.cos(math.radians(la)))
            sec = max([c["inliers"] for c in C[1:] if d(c) > 2 * sg] or [0])
            e = math.hypot((b["lat"] - la) * 111320.0, (b["lon"] - lo) * 111320.0 * math.cos(math.radians(la)))
            out.append((b["inliers"], sec, e, sg))
    return out


SC = {"inliers": lambda n, s: n, "margin": lambda n, s: n - s, "ratio x100": lambda n, s: 100 * n / (s + 10.0)}
if __name__ == "__main__":
    for tag in sys.argv[1:]:
        print("\n== %s" % tag)
        D0 = {g: [x for st in ss for x in frames("hif_or_%s_o0" % tag, st)] for g, ss in OS.GROUPS.items()}
        D7 = {g: [x for st in ss for x in frames("hif_or_%s_o700" % tag, st)] for g, ss in OS.GROUPS.items()}
        ncand = np.mean([1 if x[1] > 0 else 0 for g in D0 for x in D0[g]])
        print("frames whose true crop has a second, distinct placement: %.2f" % ncand)
        for nm, f in SC.items():
            imp = np.array([f(n, s) if e > 2 * sg else -1e9 for g in D7 for n, s, e, sg in D7[g]])
            T = np.sort(imp)[::-1][int(0.01 * len(imp))] + 1e-6
            line = "%-11s T %7.1f |" % (nm, T); tot = []
            for g in OS.GROUPS:
                A = np.array([(f(n, s), e, sg) for n, s, e, sg in D0[g]]); p = OS.pts(A[:, 0], A[:, 1], A[:, 2], T); wr = ((A[:, 0] >= T) & (A[:, 1] > 2 * A[:, 2])).sum()
                line += " %s %.2f (%d wrong) |" % (g, p.mean(), wr); tot.append(p.mean())
            print(line + " mean %.2f" % np.mean(tot))
