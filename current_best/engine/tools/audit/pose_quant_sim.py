"""How much camera-pose error does LoFTR's coarse 8-px grid alone cause? (audit 19 Nov, pose study P1; simulation on real geometry)
Per dumped answer (18 Nov pnpdiag dumps: real inliers, H, rectifier): the 'truth' correspondence of each query grid point is H(q) (continuous). Planar PnP on (q, H(q)) gives pose P0.
Then the map side is snapped to the 8-px grid with the frame's own grid phase (as LoFTR coarse does), PnP again -> pose P1. P1 vs P0 = the grid-only pose error (camera axes: x/y = tilt, z = about the optical axis).
Same pipeline as the engine/analyse.py: window px -> original (undistorted) px through the exact inverse rectification; object points = crop px x gsd on the ground plane; IPPE + LM."""
import glob, json, math, os, sys
import cv2, numpy as np
D = "/home/obliviontrek/Desktop/newdev_2026-11-18/results/pnpdiag/dump_pnp"
def to_original(px, meta, K, R, h):
    s = meta["gsd_m"]; n = meta["north_at_top_edge_m"] - (px[:, 1] + .5) * s; e = meta["east_at_left_edge_m"] + (px[:, 0] + .5) * s
    cam = np.c_[n, e, np.full(len(px), h)] @ R; uv = cam[:, :2] / cam[:, 2:3]; return uv @ K[:2, :2].T + K[:2, 2]
def pnp(obj, img, K):
    ok, rv, tv, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    best = None
    for r, t in zip(rv, tv):
        Rw2c, _ = cv2.Rodrigues(r); C = -Rw2c.T @ t.ravel()
        if C[2] >= 0: continue
        r2, t2 = cv2.solvePnPRefineLM(obj, img, K, None, r.copy(), t.copy())
        pr, _ = cv2.projectPoints(obj, r2, t2, K, None); rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
        if best is None or rep < best[0]:
            Rw2c, _ = cv2.Rodrigues(r2); best = (rep, Rw2c, -Rw2c.T @ t2.ravel())
    return best
out = []
for p in sorted(glob.glob(f"{D}/*.npz")):
    z = np.load(p); P = z["inlier_pts"]
    if len(P) < 30: continue
    K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); th, tw = z["shape"]; H = z["H"]
    q = P[:, :2]; mq = P[:, 2:]
    m_true = cv2.perspectiveTransform(q.reshape(-1, 1, 2), H).reshape(-1, 2)
    phase = np.median(np.mod(mq, 8), axis=0)
    m_snap = np.round((m_true - phase) / 8) * 8 + phase
    img = to_original(q, meta, K, R, h)
    obj = lambda m: np.c_[(th / 2 - m[:, 1]) * g, (m[:, 0] - tw / 2) * g, np.zeros(len(m))]
    a = pnp(obj(m_true), img, K); b = pnp(obj(m_snap), img, K); c = pnp(obj(mq), img, K)
    if not (a and b and c): continue
    rot = lambda Ra, Rb: np.degrees(cv2.Rodrigues(Ra @ Rb.T)[0].ravel())  # world->camera matrices: difference in camera axes
    d_snap = rot(b[1], a[1]); d_real = rot(c[1], a[1])
    out.append(dict(name=os.path.basename(p)[:-4], h=h, n=len(P), snap_tilt=float(np.hypot(*d_snap[:2])), snap_roll=float(abs(d_snap[2])),
                    real_tilt=float(np.hypot(*d_real[:2])), corr_px=float(np.median(np.hypot(*(m_snap - m_true).T)) * g / (h / K[0, 0])),
                    snap_vs_real_tilt=float(np.hypot(*(d_snap[:2] - d_real[:2])))))
A = lambda k, s: np.array([x[k] for x in s])
print(f"frames {len(out)}")
for lo, hi in ((0, 350), (350, 1000), (1000, 2100)):
    s = [x for x in out if lo <= x["h"] < hi]
    print(f"h {lo}-{hi} n={len(s)}: grid-only tilt error median {np.median(A('snap_tilt', s)):.2f} deg (p90 {np.percentile(A('snap_tilt', s), 90):.2f}); real dumped grid points vs smooth H: {np.median(A('real_tilt', s)):.2f} deg; "
          f"grid shift per point {np.median(A('corr_px', s)):.2f} original px; |simulated - real| {np.median(A('snap_vs_real_tilt', s)):.2f} deg")
json.dump(out, open(sys.argv[1], "w"))
