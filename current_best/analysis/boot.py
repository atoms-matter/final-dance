"""Bootstrap the LM pose (noise floor) and the residual pattern (model error) on every 4th frame."""
import glob, json, math, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse as A   # re-runs the summary once; cheap
rng = np.random.default_rng(0)
out = []
for p in sorted(glob.glob(f"{A.D}/results/pnpdiag/dump_pnp/*.npz"))[::4]:
    z = np.load(p); pts = z["inlier_pts"]
    if len(pts) < 30: continue
    K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); th, tw = z["shape"]
    obj = np.c_[(th / 2 - pts[:, 3]) * g, (pts[:, 2] - tw / 2) * g, np.zeros(len(pts))]
    img = A.to_original(pts[:, :2], meta, K, R, h)
    b = A.ippe(obj, img, K, R)
    if b is None: continue
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, None, b["rv"].copy(), b["tv"].copy())
    R0 = cv2.Rodrigues(rv)[0].T
    bs = []
    for _ in range(30):
        i = rng.integers(0, len(obj), len(obj))
        r2, t2 = cv2.solvePnPRefineLM(obj[i], img[i], K, None, rv.copy(), tv.copy())
        bs.append(A.rot_deg(R0, cv2.Rodrigues(r2)[0].T))
    pr, _ = cv2.projectPoints(obj, rv, tv, K, None); res = img - pr.reshape(-1, 2)
    c = K[:2, 2]; d = img - c; rad = np.linalg.norm(d, axis=1); ur = d / np.maximum(rad[:, None], 1e-6)
    radial = np.sum(res * ur, 1)
    k = np.polyfit(rad, radial, 1)[0] if len(rad) > 10 else np.nan
    out.append(dict(alt=float(A.M[os.path.basename(p)[:-4]]["alt"]), boot=float(np.median(bs)), att=A.rot_deg(R, R0), radial_slope=float(k), rep=float(np.sqrt(np.mean(np.sum(res**2, 1))))))
x = lambda k, s: np.array([r[k] for r in s])
for lo, hi in [(0, 350), (350, 1000), (1000, 2100)]:
    s = [r for r in out if lo <= r["alt"] < hi]
    print(f"alt {lo}-{hi} n={len(s)}: LM att vs CSV {np.median(x('att', s)):.2f} deg | bootstrap noise {np.median(x('boot', s)):.2f} deg | radial residual slope {np.median(x('radial_slope', s)) * 100:+.2f} px per 100 px")
