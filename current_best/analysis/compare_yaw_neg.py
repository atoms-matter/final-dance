"""PnP from three point sets of the same answers: engine (coarse grid, 8 px), control re-match (coarse, 8 px) and fine re-match (sub-pixel fine stage, 3 px).
Per set: tilt part of the CSV->PnP rotation (deg), PnP position error vs truth, and the score if the ray offset used the PnP tilt (one frame only).
Ground truth only measures. Usage: python -I compare.py"""
import glob, json, math, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse as A
SIGN = -1

R0 = f"{A.D}/results/pnpdiag2"
J = {json.loads(l)["filename"].rsplit(".", 1)[0]: json.loads(l) for l in open(f"{R0}/pnpdiag2_newdev/newdev_exact.jsonl")}
pts10 = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20


def pose(obj, img, K, R):
    b = A.ippe(obj, img, K, R)
    if b is None:
        return None
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, None, b["rv"].copy(), b["tv"].copy())
    Rp = cv2.Rodrigues(rv)[0].T
    return Rp, -cv2.Rodrigues(rv)[0].T @ tv.ravel()


stats = {k: dict(tilt=[], yaw=[], perr=[], pts_csv=0, pts_tilt=0, n=0, inl=[]) for k in ("engine", "control", "fine")}
bands = {}
for p in sorted(glob.glob(f"{R0}/dump_pnp2/*.npz")):
    nm = os.path.basename(p)[:-4]; r = J.get(nm)
    if r is None or r["status"] != "match" or "fine" not in r["debug"]:
        continue
    z = np.load(p)
    sets = {"engine": z["inlier_pts"]}
    for k, d in (("control", "dump_coarse"), ("fine", "dump_fine")):
        f = f"{R0}/{d}/{nm}.npz"
        if os.path.exists(f):
            sets[k] = np.load(f)["inlier_pts"]
    if len(sets) < 3:
        continue
    K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); tile = json.loads(str(z["tile"])); th, tw = z["shape"]
    m = A.M[nm]; tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"]); s = math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"]))
    ray = r["debug"]["fine"]["answer"]["ray"]; gl, gn = ray["ground_lat"], ray["ground_lon"]

    def score(axis):
        n, e = -h * axis[0] / axis[2], -h * axis[1] / axis[2]
        lat = gl + n / 111320.0; lon = gn + e / (111320.0 * math.cos(math.radians(gl)))
        return pts10(math.hypot((lat - tl) * 111320.0, (lon - tn) * 111320.0 * math.cos(math.radians(tl))), s)

    p_csv = score(R[:, 2])
    a = float(m["alt"]); bk = "<350" if a < 350 else "350-1000" if a < 1000 else ">=1000"
    for k, pts in sets.items():
        st = stats[k]; st["n"] += 1; st["pts_csv"] += p_csv; st["inl"].append(len(pts))
        bd = bands.setdefault((bk, k), [0, 0, 0])
        bd[0] += 1; bd[1] += p_csv
        if len(pts) < 30:
            st["pts_tilt"] += p_csv; bd[2] += p_csv; continue
        obj = np.c_[(th / 2 - pts[:, 3]) * g, (pts[:, 2] - tw / 2) * g, np.zeros(len(pts))]
        img = A.to_original(pts[:, :2], meta, K, R, h)
        out = pose(obj, img, K, R)
        if out is None:
            st["pts_tilt"] += p_csv; bd[2] += p_csv; continue
        Rp, C = out
        v = np.degrees(cv2.Rodrigues(R.T @ Rp)[0].ravel())
        st["tilt"].append(math.hypot(v[0], v[1])); st["yaw"].append(abs(v[2])); st["perr"].append(A.pos_err(C, tile, (tl, tn)))
        q = score(cv2.Rodrigues(np.array([0.0, 0.0, SIGN * math.radians(v[2])]))[0] @ R[:, 2])   # CSV ray offset turned about the world vertical by the image heading change
        st["pts_tilt"] += q; bd[2] += q

print("set      n    inliers  tilt vs CSV  |yaw| vs CSV  PnP pos err   score: CSV tilt -> PnP tilt (answered frames only)")
for k, st in stats.items():
    print(f"{k:8s} {st['n']:3d}  {np.median(st['inl']):6.0f}   {np.median(st['tilt']):6.2f} deg   {np.median(st['yaw']):6.2f} deg   {np.median(st['perr']):7.1f} m    "
          f"{st['pts_csv'] / 10 / st['n']:.4f} -> {st['pts_tilt'] / 10 / st['n']:.4f}")
for (bk, k), (n, a, b) in sorted(bands.items()):
    print(f"  {bk:9s} {k:8s} n={n:3d}  CSV tilt {a / 10 / n:.3f}  PnP tilt {b / 10 / n:.3f}")
