"""W3 evidence from the exhaustive logs (they already hold grid windows at the matching gsd x1.0 for every rank and x1.5 for the top-k):
HyTES frames by altitude band: matching gsd g (m/px), and which scale finds a correct window (valid, within 2 sigma): x1.0 only, x1.5 only, both,
neither; best correct inliers per scale. If x1.5 adds frames that x1.0 misses at high altitude, coarser matching has an effect worth a x2 test;
if not, W3 is closed.   why_gsd.py TAGS"""
import os, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP, stage1_loss as SL
from why_train import load, grp
F = load(sys.argv[1]); B = defaultdict(Counter); G = defaultdict(list)
for k, (x, m) in F.items():
    if grp(*k) != "HyTES":
        continue
    e = x["debug"]["exh"]; alt = float(m["alt"]); sg = SL.sigma(alt, float(m["cam_fx"])); tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"])
    R2 = float(os.environ.get("R2", "1.5")); best = {1.0: 0, R2: 0}
    for r in e["runs"]:
        if r["policy"] != "grid":
            continue
        for w in r["wins"]:
            if w[2] and w[3] is not None and RP.haversine(w[3], w[4], tl, tn) <= 2 * sg:
                best[r["gsd"]] = max(best.get(r["gsd"], 0), w[1])
    band = "<1000" if alt < 1000 else "1000-2000" if alt < 2000 else ">=2000"
    a, b = best[1.0] > 0, best.get(R2, 0) > 0
    B[band]["both" if a and b else "x1.0 only" if a else ("x1.5 only" if R2 == 1.5 else "x%.2g only" % R2) if b else "neither"] += 1
    gg = e.get("g") or {}; gg = (gg.get("1.0") or [0])[0] if isinstance(gg, dict) else gg
    G[band].append((float(gg or 0), best[1.0], best.get(R2, 0)))
for band in ("<1000", "1000-2000", ">=2000"):
    n = sum(B[band].values()); A = np.array(G[band])
    if not n:
        continue
    print("%-10s n %4d | g m/px median %.2f | correct window at: %s | median best inliers when found x1.0 %.0f x1.5 %.0f" % (
        band, n, np.median(A[:, 0]), ", ".join("%s %.3f" % (c, B[band][c] / n) for c in ("both", "x1.0 only", "x1.5 only" if R2 == 1.5 else "x%.2g only" % R2, "neither")),
        np.median(A[A[:, 1] > 0, 1]) if (A[:, 1] > 0).any() else 0, np.median(A[A[:, 2] > 0, 2]) if (A[:, 2] > 0).any() else 0))
