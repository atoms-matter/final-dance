"""Loss classes per group for one exhaustive run (stage1_loss.classify), plus, for 'position' frames, the error in sigma and in canvas px of the
coarse grid: bf answers come from coarse-cell (8 px) positions with no fine refinement.  why_loss.py TAGS"""
import sys, os
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP, stage1_loss as SL
from why_train import load, grp
F = load(sys.argv[1]); L = defaultdict(Counter); N = Counter(); pos = defaultdict(list)
for k, (x, m) in F.items():
    e = x["debug"]["exh"]; d = RP.replay(RP.Frame(x), dict(e["cfg"], lowalt=e.get("lowalt"))); err, p = RP.score(d, m)
    c, lost = SL.classify(x, m, d, err, p, 0.0)[:2]; g = grp(*k); N[g] += 1
    if c:
        L[g][c] += lost / 10
    if err is not None and d["status"] == "match":
        pos[g].append(err / SL.sigma(float(m["alt"]), float(m["cam_fx"])))
for g in sorted(N):
    a = np.array(pos[g])
    print("%-11s n %4d | loss/frame: %s | answered err in sigma: median %.2f p75 %.2f  share 1-8 sigma %.3f" % (
        g, N[g], " ".join("%s %.3f" % (c, L[g][c] / N[g]) for c in SL.CLS), np.median(a), np.percentile(a, 75), ((a > 1) & (a <= 8)).mean()))
