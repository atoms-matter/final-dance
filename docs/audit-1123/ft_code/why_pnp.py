"""Answer position: current camera-foot (metadata attitude) vs planar PnP (pose from the match itself; logged in debug.pnp on the final answer),
on the frames answered under the logged config, per group and altitude band. Points with the competition bands (replay.points).
  why_pnp.py TAGS"""
import os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP
from why_train import load, grp
USED = defaultdict(int)
F = load(sys.argv[1]); R = defaultdict(list); miss = defaultdict(int)
for k, (x, m) in F.items():
    if x.get("status") != "match" or x.get("err_m") is None:
        continue
    an = (((x.get("debug") or {}).get("fine") or {}).get("answer") or {}); pn = an.get("pnp"); USED[an.get("used")] += 1
    g = grp(*k)
    if not pn or pn.get("lat") is None:
        miss[g] += 1; continue
    tl, tn, alt, fx = float(m["lat_gtruth"]), float(m["lon_gtruth"]), float(m["alt"]), float(m["cam_fx"])
    e0 = float(x["err_m"]); e1 = RP.haversine(pn["lat"], pn["lon"], tl, tn)
    R[g].append((alt, e0, e1, RP.points(e0, alt, fx) / 10, RP.points(e1, alt, fx) / 10))
for g in sorted(set(R) | set(miss)):
    A = np.array(R[g]) if R[g] else np.zeros((0, 5))
    print("== %s answered with pnp %d (no pnp logged %d)" % (g, len(A), miss[g]))
    if not len(A):
        continue
    for lo, hi in ((0, 300), (300, 1000), (1000, 2000), (2000, 1e9), (0, 1e9)):
        s = A[(A[:, 0] >= lo) & (A[:, 0] < hi)]
        if len(s):
            print("   alt %4d-%-5s n %4d | err m median foot %6.1f pnp %6.1f | pnp closer %.2f | points/answer foot %.3f pnp %.3f (%+.3f)" % (
                lo, "" if hi > 1e8 else int(hi), len(s), np.median(s[:, 1]), np.median(s[:, 2]), (s[:, 2] < s[:, 1]).mean(), s[:, 3].mean(), s[:, 4].mean(), s[:, 4].mean() - s[:, 3].mean()))
print("answer position used:", dict(USED))
