"""Per-frame image pose (planar PnP on the dumped inliers, smooth H correspondences) vs the CSV/IMU camera attitude, in camera axes (audit 19 Nov, pose P1).
Rotation R_csv^T R_img as a rotation vector in camera axes: x/y = tilt components, z = about the optical axis (heading). The constant part (median = mount angle + any convention offset)
is reported, then the per-frame scatter around it (robust SD), by height. Also: image-pose position error vs ray (the engine answer) for reference."""
import csv, glob, json, math, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from pose_quant_sim import to_original, pnp
D = "/home/obliviontrek/Desktop/newdev_2026-11-18/results/pnpdiag/dump_pnp"
M = {r["filename"].rsplit(".", 1)[0]: r for r in csv.DictReader(open("/home/obliviontrek/Desktop/newdev_2026-11-18/meta/metadata.csv"))}
rows = []
for p in sorted(glob.glob(f"{D}/*.npz")):
    z = np.load(p); P = z["inlier_pts"]; name = os.path.basename(p)[:-4]
    if len(P) < 30: continue
    K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); th, tw = z["shape"]; H = z["H"]
    q = P[:, :2]; m_true = cv2.perspectiveTransform(q.reshape(-1, 1, 2), H).reshape(-1, 2)
    img = to_original(q, meta, K, R, h); obj = np.c_[(th / 2 - m_true[:, 1]) * g, (m_true[:, 0] - tw / 2) * g, np.zeros(len(q))]
    b = pnp(obj, img, K)
    if not b: continue
    # camera->world of the image pose: world here = (north, east, up?) object frame: obj (n, e, 0); R here is camera->NED. Convert the PnP world (n, e, z_up? z=0 plane) to NED: z axis flips.
    Rw2c = b[1]; Rc2w_img = Rw2c.T; F = np.diag([1, 1, -1.0]) if False else np.eye(3)
    d = cv2.Rodrigues(R.T @ Rc2w_img)[0].ravel()  # R: camera->NED (csv); both camera->"n,e,down" if obj z is down
    rows.append(dict(name=name, h=h, d=d.tolist(), n=len(P)))
D3 = np.array([r["d"] for r in rows]); Hh = np.array([r["h"] for r in rows])
deg = np.degrees(D3)
print("check frame convention: median |rotation| deg", np.median(np.linalg.norm(deg, axis=1)).round(2))
med = np.median(deg, axis=0); print("constant part (median, camera axes x, y, z) deg:", med.round(3))
r = deg - med
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
for lo, hi in ((0, 350), (350, 1000), (1000, 2100), (0, 2100)):
    k = (Hh >= lo) & (Hh < hi)
    print(f"h {lo}-{hi} n={k.sum()}: per-frame scatter (robust SD) tilt x {rsd(r[k,0]):.2f}, tilt y {rsd(r[k,1]):.2f}, about axis {rsd(r[k,2]):.2f} deg; median |tilt| {np.median(np.hypot(r[k,0], r[k,1])):.2f} deg")
json.dump(dict(rows=rows, const=med.tolist()), open(sys.argv[1], "w"))
