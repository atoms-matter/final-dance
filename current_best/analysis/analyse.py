"""PnP attitude diagnostic (18 Nov): why is the per-frame image pose ~4 deg off the CSV attitude?
Input: results/pnpdiag/dump_pnp/<name>.npz (everything planar PnP sees, saved by the /repo_dump engine) + meta/metadata.csv.
Output: pnpdiag/rows.json (one row per frame) and a printed summary. Run with a Python that has cv2 + scipy.
Ground truth is used ONLY to measure, never to choose anything that ships."""
import csv, glob, json, math, os, sys
import cv2
import numpy as np

D = os.path.dirname(os.path.abspath(__file__)) + "/.."
M = {r["filename"].rsplit(".", 1)[0]: r for r in csv.DictReader(open(f"{D}/meta/metadata.csv"))}


def to_original(px, meta, K, R, h):
    s = meta["gsd_m"]
    n = meta["north_at_top_edge_m"] - (px[:, 1] + .5) * s
    e = meta["east_at_left_edge_m"] + (px[:, 0] + .5) * s
    cam = np.c_[n, e, np.full(len(px), h)] @ R
    uv = cam[:, :2] / cam[:, 2:3]
    return uv @ K[:2, :2].T + K[:2, 2]


def rot_deg(Ra, Rb):
    d = Ra.T @ Rb
    return math.degrees(math.acos(np.clip((np.trace(d) - 1) / 2, -1, 1)))


def tilt_dir(Rc2w):
    """optical axis (camera z) in NED: tilt magnitude (deg) and the ground offset direction."""
    z = Rc2w[:, 2]
    return math.degrees(math.acos(np.clip(z[2], -1, 1))), z


def ippe(obj, img, K, R_csv):
    ok, rv, tv, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    best = None
    for r, t in zip(rv, tv):
        Rw2c, _ = cv2.Rodrigues(r); C = -Rw2c.T @ t.ravel()
        if C[2] >= 0:
            continue
        pr, _ = cv2.projectPoints(obj, r, t, K, None)
        rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
        cand = dict(R=Rw2c.T, C=C, rep=rep, rv=r, tv=t, att=rot_deg(R_csv, Rw2c.T))
        if best is None or (rep, cand["att"]) < (best["rep"], best["att"]):
            best = cand
    return best


def pos_err(C, tile, truth):
    clat, clon = (tile["lat_min"] + tile["lat_max"]) / 2, (tile["lon_min"] + tile["lon_max"]) / 2
    lat = clat + C[0] / 111320.0
    lon = clon + C[1] / (111320.0 * math.cos(math.radians(clat)))
    return math.hypot((lat - truth[0]) * 111320.0, (lon - truth[1]) * 111320.0 * math.cos(math.radians(truth[0])))


rows = []
for p in sorted(glob.glob(f"{D}/results/pnpdiag/dump_pnp/*.npz")):
    name = os.path.basename(p)[:-4]
    z = np.load(p)
    m = M[name]
    pts = z["inlier_pts"]
    if len(pts) < 6:
        continue
    K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"])
    meta, tile = json.loads(str(z["meta"])), json.loads(str(z["tile"]))
    th, tw = z["shape"]
    obj = np.c_[(th / 2 - pts[:, 3]) * g, (pts[:, 2] - tw / 2) * g, np.zeros(len(pts))]
    img = to_original(pts[:, :2], meta, K, R, h)
    truth = (float(m["lat_gtruth"]), float(m["lon_gtruth"]))
    b = ippe(obj, img, K, R)
    if b is None:
        continue
    r = dict(name=name, alt=float(m["alt"]), n=len(pts), inl=float(z["inl"]), h=h, rep=b["rep"], att=b["att"], err=pos_err(b["C"], tile, truth),
             hp=-b["C"][2], tilt_csv=tilt_dir(R)[0], tilt_pnp=tilt_dir(b["R"])[0])
    # S1a: LM refinement from the IPPE pose
    rv, tv = cv2.solvePnPRefineLM(obj, img, K, None, b["rv"].copy(), b["tv"].copy())
    Rw2c, _ = cv2.Rodrigues(rv); C = -Rw2c.T @ tv.ravel()
    r.update(att_lm=rot_deg(R, Rw2c.T), err_lm=pos_err(C, tile, truth))
    # S1b: tight RANSAC (2 px) on the original pixels
    ok, rv2, tv2, inl = cv2.solvePnPRansac(obj, img, K, None, reprojectionError=2.0, iterationsCount=500, flags=cv2.SOLVEPNP_IPPE)
    if ok and inl is not None and len(inl) >= 6:
        rv2, tv2 = cv2.solvePnPRefineLM(obj[inl[:, 0]], img[inl[:, 0]], K, None, rv2, tv2)
        Rw2c, _ = cv2.Rodrigues(rv2); C = -Rw2c.T @ tv2.ravel()
        r.update(att_t2=rot_deg(R, Rw2c.T), err_t2=pos_err(C, tile, truth), n_t2=int(len(inl)))
    # S2: coverage of the original frame by the inliers
    W, Hh = json.loads(str(z["cam"]))["width"], json.loads(str(z["cam"]))["height"]
    hull = cv2.convexHull(img.astype(np.float32))
    r.update(cover=float(cv2.contourArea(hull)) / (W * Hh), spread=float(np.sqrt(np.trace(np.cov(img.T)))) / math.hypot(W, Hh),
             img_dx=float(np.ptp(img[:, 0])) / W, img_dy=float(np.ptp(img[:, 1])) / Hh)
    # S3: quantisation of the matches (coarse grid): fractional part of the map / query pixel coordinates
    r.update(frac_map=float(np.mean(np.abs(((pts[:, 2:] + 0.5) % 8) - 4))), frac_q=float(np.mean(np.abs(((pts[:, :2] + 0.5) % 8) - 4))))
    # S3b: residuals of the CSV-pose projection, as a function of radius from the principal point (model error -> radial trend)
    rv0, _ = cv2.Rodrigues(R.T)
    rows.append(r)

json.dump(rows, open(os.path.dirname(os.path.abspath(__file__)) + "/rows.json", "w"))
A = lambda k, s=None: np.array([x[k] for x in (s or rows) if k in x])
print(f"frames {len(rows)}")
for lo, hi in [(0, 350), (350, 1000), (1000, 2100)]:
    s = [x for x in rows if lo <= x["alt"] < hi]
    print(f"alt {lo}-{hi} n={len(s)}: att IPPE {np.median(A('att', s)):.2f} LM {np.median(A('att_lm', s)):.2f} tight2px {np.median(A('att_t2', s)):.2f} deg | "
          f"pos err IPPE {np.median(A('err', s)):.1f} LM {np.median(A('err_lm', s)):.1f} tight {np.median(A('err_t2', s)):.1f} m | rep {np.median(A('rep', s)):.2f}px | "
          f"cover {np.median(A('cover', s)):.2f} dx {np.median(A('img_dx', s)):.2f} dy {np.median(A('img_dy', s)):.2f} | n {np.median(A('n', s)):.0f} | hp/h {np.median(A('hp', s) / A('h', s)):.3f}")
c = np.corrcoef(A("cover"), A("att"))[0, 1]
print(f"corr(cover, att err) {c:+.2f};  grid frac (|x mod 8 - 4|, 2 = uniform, 4 = on grid) map {np.median(A('frac_map')):.2f} query {np.median(A('frac_q')):.2f}")
