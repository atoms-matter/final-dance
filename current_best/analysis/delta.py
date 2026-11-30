"""Direction of the LM-pose vs CSV rotation difference, in the camera frame: constant (model offset) or scattered (per-frame)?"""
import glob, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse as A
V = []; alts = []
for p in sorted(glob.glob(f"{A.D}/results/pnpdiag/dump_pnp/*.npz")):
    z = np.load(p); pts = z["inlier_pts"]
    if len(pts) < 30: continue
    K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); th, tw = z["shape"]
    obj = np.c_[(th / 2 - pts[:, 3]) * g, (pts[:, 2] - tw / 2) * g, np.zeros(len(pts))]
    img = A.to_original(pts[:, :2], meta, K, R, h)
    b = A.ippe(obj, img, K, R)
    if b is None: continue
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, None, b["rv"].copy(), b["tv"].copy())
    Rp = cv2.Rodrigues(rv)[0].T          # camera -> world (PnP)
    d = R.T @ Rp                          # CSV camera frame -> PnP camera frame
    V.append(np.degrees(cv2.Rodrigues(d)[0].ravel())); alts.append(float(A.M[os.path.basename(p)[:-4]]["alt"]))
V = np.array(V); alts = np.array(alts)
print("rotation CSV->PnP in camera axes (x right, y down, z optical), deg")
for lo, hi in [(0, 350), (350, 1000), (1000, 2100), (0, 2100)]:
    k = (alts >= lo) & (alts < hi)
    print(f"alt {lo}-{hi} n={k.sum()}: median {np.round(np.median(V[k], 0), 2)}  IQR x {np.percentile(V[k,0],25):.2f}..{np.percentile(V[k,0],75):.2f}  y {np.percentile(V[k,1],25):.2f}..{np.percentile(V[k,1],75):.2f}  z {np.percentile(V[k,2],25):.2f}..{np.percentile(V[k,2],75):.2f}")
