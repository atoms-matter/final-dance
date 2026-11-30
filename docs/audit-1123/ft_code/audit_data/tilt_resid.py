"""What is left in the shipped image-tilt error (dev2, >= 350 m)? (1) Does it follow quantities the image tilt cannot see but dtruth absorbs
(heading error proxy = detrended homography rotation; height error proxy = matched scale - 1)? (2) Is the PnP reprojection residual spatially
structured (a smooth field = a geometric model / map mismatch) or independent per match? Both from existing dumps / logs."""
import json, math, sys, numpy as np, cv2
sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/ft_code/audit_data")
A = "/scratch/yashm.iitp/audit_1121/"
T = {r["name"]: r for r in json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/tilt_all.json"))}
L = {}
for l in open(A + "runs/dev2_gate20/rows.jsonl"):
    x = json.loads(l); a = (x.get("debug", {}).get("fine") or {}).get("answer")
    if isinstance(a, dict): L[x["filename"].rsplit(".", 1)[0]] = a
X = []
for n, r in T.items():
    if r["h"] < 350 or "shipped" not in r["est"] or n not in L: continue
    a = L[n]; rg = a.get("rot_guard") or {}; hn = a.get("height_notes") or {}
    e = np.array(r["est"]["shipped"]) - np.array(r["T"])
    X.append(dict(e=e, rot=rg.get("rot_detrended", 0.0) or 0.0, sc=(hn.get("scale_raw") or 1.0) - 1.0, roll=rg.get("roll", 0.0) or 0.0, h=r["h"]))
E = np.array([x["e"] for x in X]); E = E - np.median(E, 0)
for nm in ("rot", "sc", "roll"):
    v = np.array([x[nm] for x in X])
    print("corr(residual x, %s) %+.2f | corr(residual y, %s) %+.2f" % (nm, np.corrcoef(v, E[:, 0])[0, 1], nm, np.corrcoef(v, E[:, 1])[0, 1]))
F = np.c_[np.ones(len(X)), [x["rot"] for x in X], [x["sc"] for x in X], [x["roll"] for x in X]]
for ax in (0, 1):
    b, *_ = np.linalg.lstsq(F, E[:, ax], rcond=None); res = E[:, ax] - F @ b
    print("axis %s: variance explained by heading / scale / roll proxies %.0f %%" % ("xy"[ax], 100 * (1 - res.var() / E[:, ax].var())))
