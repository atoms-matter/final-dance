"""P4 position error vs camera tilt: does (answer - truth) follow alt * tan(tilt) along the tilt direction (i.e. the answer is where the image
centre looks, the truth is the point under the camera, or the reverse)? Least-squares gain c in  err_vec = c * pred_vec, plus R^2.
pred_vec (E, N) for pitch p (nose-up +) and roll r (right-wing-down +), heading yaw: forward = (sin yaw, cos yaw), right = (cos yaw, -sin yaw);
look offset = alt * (tan p * forward + tan r * right). Signs of p / r are tried both ways (the convention is checked, not assumed).
  why_tilt.py TAGS"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP
from why_train import load, grp
from why_pos import en
F = load(sys.argv[1]); E = []; Pv = []
for k, (x, m) in F.items():
    if grp(*k) != "P4":
        continue
    e = x["debug"]["exh"]; d = RP.replay(RP.Frame(x), dict(e["cfg"], lowalt=e.get("lowalt"))); err, p = RP.score(d, m)
    if err is None or d["status"] != "match" or p == RP.FAR:
        continue
    E.append(en(d["lat"], d["lon"], float(m["lat_gtruth"]), float(m["lon_gtruth"])))
    a, y, pt, r = float(m["alt"]), math.radians(float(m["yaw"])), math.tan(math.radians(float(m["pitch"]))), math.tan(math.radians(float(m["roll"])))
    Pv.append((a * pt * math.sin(y), a * pt * math.cos(y), a * r * math.cos(y), -a * r * math.sin(y)))
E = np.array(E); Pv = np.array(Pv)
print("P4 answered", len(E), "| median |err| %.1f m | median |tilt offset| %.1f m" % (np.median(np.linalg.norm(E, axis=1)),
      np.median(np.linalg.norm(Pv[:, :2] + Pv[:, 2:], axis=1))))
for sp in (1, -1):
    for sr in (1, -1):
        pred = sp * Pv[:, :2] + sr * Pv[:, 2:]
        c = (E * pred).sum() / max((pred * pred).sum(), 1e-9)
        res = E - c * pred; r2 = 1 - (res ** 2).sum() / (E ** 2).sum()
        print("pitch sign %+d roll sign %+d: gain %.2f  R^2 %.3f  | median |err| after removing c*pred %.1f m" % (sp, sr, c, r2, np.median(np.linalg.norm(res, axis=1))))
# free 2x4 linear fit (any convention mix), as an upper bound of what attitude explains
X = Pv; W, *_ = np.linalg.lstsq(X, E, rcond=None); res = E - X @ W
print("free linear fit on (pitch, roll) terms: R^2 %.3f  median |err| after %.1f m" % (1 - (res ** 2).sum() / (E ** 2).sum(), np.median(np.linalg.norm(res, axis=1))))
