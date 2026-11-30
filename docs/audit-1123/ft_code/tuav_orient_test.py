"""Orientation check of the Thermal-UAV TRAINING pairs (22 Nov, user question): 20 clean positive pairs (lowdata.make_pair, the renderer the adapters
trained on), matched by s250 brute force as rendered and with the query canvas rotated 180 deg; correct = homography within 3 px of the pair's truth."""
import os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/scratch/yashm.iitp/thermal_uav/ftlow/code")
import lowdata as LD, hif_cmp as HC
rows = [LD._frame_row(r) for r in LD.load_labels(("train",), ("good",))]
f, tol, _ = HC.matcher("bf:/scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt")
g = np.random.default_rng(0); res = {0: [], 180: []}; n = 0
for i in g.choice(len(rows), 60, replace=False):
    try:
        p = LD.make_pair(rows[int(i)], int(i), "pos", jitter=False)
    except Exception:
        continue
    for rot in (0, 180):
        q = dict(p)
        if rot:
            q["img0"] = np.ascontiguousarray(np.rot90(p["img0"], 2)); q["valid0"] = np.ascontiguousarray(np.rot90(p["valid0"], 2))
        a, b = f(q)
        if rot and len(a):
            h, w = p["img0"].shape; a = np.c_[w - 1 - a[:, 0], h - 1 - a[:, 1]]   # back to the unrotated query frame, so the truth applies
        fi = HC.fits(a, b, p, tol); n_inl, err = fi["homog"]
        res[rot].append((len(a), n_inl, err))
    n += 1
    if n >= 20: break
for rot, v in res.items():
    v = np.array(v, float)
    print("rotation %3d: pairs %d | median matches %d | median homography inliers %d | correct (centre error <= 3 m) %d of %d" % (rot, len(v), np.median(v[:, 0]), np.median(v[:, 1]), int((v[:, 2] <= 3).sum()), len(v)))
