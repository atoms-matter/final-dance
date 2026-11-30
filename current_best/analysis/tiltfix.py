"""Per-frame position with the image's own tilt (one frame only, no calibration): ground point from H (as shipped) minus the ray offset
computed from (a) CSV rotation (shipped), (b) CSV rotation corrected by the PnP tilt (x, y components only), (c) blends, (d) full PnP rotation."""
import glob, json, math, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse as A
J = {json.loads(l)["filename"].rsplit(".", 1)[0]: json.loads(l) for l in open(f"{A.D}/results/pnpdiag/pnpdiag_newdev/newdev_exact.jsonl")}
def pts10(e, s): return 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
W = [0, 0.25, 0.5, 0.75, 1.0]
tot = {f"tilt{w}": 0 for w in W}; tot["full"] = 0; tot["tilt1_yaw"] = 0
band = {}
base = sum(r["points"] for r in J.values())
n_done = 0
for p in sorted(glob.glob(f"{A.D}/results/pnpdiag/dump_pnp/*.npz")):
    nm = os.path.basename(p)[:-4]; r = J.get(nm)
    if r is None or r["status"] != "match" or "fine" not in r["debug"]: continue
    z = np.load(p); pts = z["inlier_pts"]
    K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); th, tw = z["shape"]
    m = A.M[nm]; tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"])
    s = math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"]))
    ray = r["debug"]["fine"]["answer"]["ray"]; gl, gn = ray["ground_lat"], ray["ground_lon"]
    def score(axis):
        n, e = -h * axis[0] / axis[2], -h * axis[1] / axis[2]
        lat = gl + n / 111320.0; lon = gn + e / (111320.0 * math.cos(math.radians(gl)))
        return pts10(math.hypot((lat - tl) * 111320.0, (lon - tn) * 111320.0 * math.cos(math.radians(tl))), s)
    p0 = score(R[:, 2])
    if abs(p0 - r["points"]) > 0 and n_done < 3: print("note: replay != logged", nm, p0, r["points"]); n_done += 1
    ok = len(pts) >= 30
    if ok:
        obj = np.c_[(th / 2 - pts[:, 3]) * g, (pts[:, 2] - tw / 2) * g, np.zeros(len(pts))]
        img = A.to_original(pts[:, :2], meta, K, R, h)
        b = A.ippe(obj, img, K, R); ok = b is not None
    if ok:
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, None, b["rv"].copy(), b["tv"].copy())
        Rp = cv2.Rodrigues(rv)[0].T
        v = cv2.Rodrigues(R.T @ Rp)[0].ravel()
    for w in W:
        if ok:
            vv = np.array([v[0], v[1], 0.0]) * w
            tot[f"tilt{w}"] += score((R @ cv2.Rodrigues(vv)[0])[:, 2])
        else:
            tot[f"tilt{w}"] += p0
    tot["full"] += score(Rp[:, 2]) if ok else p0
    tot["tilt1_yaw"] += score((R @ cv2.Rodrigues(v)[0])[:, 2]) if ok else p0
    a = float(m["alt"]); key = "<350" if a < 350 else "350-1000" if a < 1000 else ">=1000"
    bd = band.setdefault(key, {"csv": 0, "tilt0.5": 0, "tilt1.0": 0, "n": 0})
    bd["n"] += 1; bd["csv"] += p0
    if ok:
        bd["tilt0.5"] += score((R @ cv2.Rodrigues(np.array([v[0], v[1], 0]) * 0.5)[0])[:, 2]); bd["tilt1.0"] += score((R @ cv2.Rodrigues(np.array([v[0], v[1], 0]))[0])[:, 2])
    else:
        bd["tilt0.5"] += p0; bd["tilt1.0"] += p0
unans = base - sum(r["points"] for r in J.values() if r["status"] == "match" and "fine" in r["debug"])
print(f"run total {base / 10 / 500:.4f}")
for k, v in tot.items(): print(f"{k:10s} {(v + unans) / 10 / 500:.4f}")
for k, v in band.items(): print(k, v["n"], {kk: round(vv / 10 / v["n"], 3) for kk, vv in v.items() if kk != "n"})
