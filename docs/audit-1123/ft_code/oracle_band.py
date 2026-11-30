"""Offline: inlier threshold per altitude band (T_band = inliers at which 1 % of the beside-crop wrong placements IN THAT BAND pass, pooled over datasets) vs one pooled T.
  oracle_band.py TAG ..."""
import math, sys
import numpy as np
import oracle_score as OS
BANDS = [(0, 200), (200, 500), (500, 1000), (1000, 1e9)]


def fr(tag, st):
    import csv, glob, json
    if st not in OS.META:
        OS.META[st] = {r["filename"]: r for r in csv.DictReader(open(OS.B + "sets/%s/metadata.csv" % st))}
    out = []
    for f in glob.glob(OS.B + "results/%s/%s_exact.jsonl" % (tag, st)):
        for x in map(json.loads, open(f)):
            r = OS.META[st][x["filename"]]; la, lo, alt, fx = float(r["lat_gtruth"]), float(r["lon_gtruth"]), float(r["alt"]), float(r["cam_fx"])
            C = [c for c in (((x.get("debug") or {}).get("fine") or {}).get("candidates") or []) if c.get("ok") and "lat" in c]
            sg = math.hypot(8.0, 3.0 * alt / fx)
            if C:
                c = max(C, key=lambda c: c["inliers"]); v = c["inliers"]; e = math.hypot((c["lat"] - la) * 111320.0, (c["lon"] - lo) * 111320.0 * math.cos(math.radians(la)))
            else:
                v, e = 0, float("inf")
            out.append((v, e, sg, alt))
    return out


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        imp = np.array([x for g in OS.GROUPS.values() for st in g for x in fr("hif_or_%s_o700" % tag, st)])
        w = imp[imp[:, 1] > 2 * imp[:, 2]]
        Tall = np.sort(np.where(imp[:, 1] > 2 * imp[:, 2], imp[:, 0], 0))[::-1][int(0.01 * len(imp))] + 1
        TB = []
        for lo, hi in BANDS:
            m = (imp[:, 3] >= lo) & (imp[:, 3] < hi); v = np.where(imp[m, 1] > 2 * imp[m, 2], imp[m, 0], 0)
            TB.append(np.sort(v)[::-1][int(0.01 * len(v))] + 1 if len(v) else Tall)
        print("\n== %s pooled T %d | per band %s (impostor frames per band %s)" % (tag, Tall, TB, [int(((imp[:, 3] >= lo) & (imp[:, 3] < hi)).sum()) for lo, hi in BANDS]))
        for nm, Tf in (("pooled", lambda a: Tall), ("per band", lambda a: TB[[i for i, (lo, hi) in enumerate(BANDS) if lo <= a < hi][0]])):
            line = "%-9s|" % nm; tot = []
            for g, ss in OS.GROUPS.items():
                F = np.array([x for st in ss for x in fr("hif_or_%s_o0" % tag, st)]); T = np.array([Tf(a) for a in F[:, 3]])
                p = OS.pts(F[:, 0], F[:, 1], F[:, 2], T); wr = ((F[:, 0] >= T) & (F[:, 1] > 2 * F[:, 2])).sum()
                I = np.array([x for st in ss for x in fr("hif_or_%s_o700" % tag, st)]); TI = np.array([Tf(a) for a in I[:, 3]])
                line += " %s %.2f (%d wrong, imp %.3f) |" % (g, p.mean(), wr, ((I[:, 0] >= TI) & (I[:, 1] > 2 * I[:, 2])).mean()); tot.append(p.mean())
            print(line + " mean %.2f" % np.mean(tot))
