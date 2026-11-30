"""5b prototype (23 Nov): dense feature alignment of the pose, training-free, replay. dense_align.py SET OUT N
Start: the 5a MAP pose (same priors). Then render the map crop into the query camera through the GLO-30 surface (render-and-compare): for every pixel of a
stride-4 grid of the undistorted query, intersect its ray with the ground (DEM, 2 fixed-point steps), sample the map crop there. Residual = difference of
L2-normalised oriented-gradient (CFOG-style, polarity-free) features of the query and of the rendered map at the grid, Huber-weighted (IRLS); plus the
5a priors (tilt, heading, height). Gauss-Newton by scipy least squares (numerical Jacobian over the 6 pose parameters).
The undistorted query is rebuilt from the dumped rectified window (it was made from it with the IMU pose: invertible within the footprint).
Output: OUT_dense.json (per frame: tilt of the MAP start and of the dense refinement, dtruth, time)."""
import json, math, os, sys, time, glob
import cv2, numpy as np
from scipy.optimize import least_squares
SET, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.argv = ["pose_replay.py", SET, "/dev/null"]
import importlib.util
spec = importlib.util.spec_from_file_location("PR", "/scratch/yashm.iitp/hif_fine_v1/ft_code/audit_data/pose_replay.py"); PR = importlib.util.module_from_spec(spec); spec.loader.exec_module(PR)
REC = {r["name"]: r for r in json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/pr_%s_rec.json" % SET))}


def featq(img):
    return PR.desc(img)


def one(path):
    name = os.path.basename(path)[:-4]; r0 = REC.get(name)
    if r0 is None or r0["h"] < 350: return None
    t0 = time.time()
    z = np.load(path); K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); tile = json.loads(str(z["tile"])); th, tw = [int(v) for v in z["shape"]]
    clat, clon = (tile["lat_min"] + tile["lat_max"]) / 2, (tile["lon_min"] + tile["lon_max"]) / 2
    crop = z["crop"] if "crop" in z.files and z["crop"].size else PR.mapc().crop(clat, clon, tw * g, th * g, g)
    crop = (crop if crop.ndim == 2 else crop.mean(-1)).astype(np.float32)
    if crop.shape[:2] != (th, tw): crop = cv2.resize(crop, (tw, th))
    # DEM grid over the crop (heights relative to the crop-centre ground), 32 x 32 samples, bilinear
    g0 = PR.DEM.ground(clat, clon) or 0.0
    gy_, gx_ = np.linspace(0, th - 1, 32), np.linspace(0, tw - 1, 32)
    Z = np.array([[((PR.DEM.ground(clat + (th / 2 - yy) * g / 111320.0, clon + (xx - tw / 2) * g / (111320.0 * math.cos(math.radians(clat)))) or g0) - g0) for xx in gx_] for yy in gy_], np.float32)
    def ground_z(n, e):   # down axis: z = -(height above the crop-centre ground)
        cx = (e / g + tw / 2) / (tw - 1) * 31; cy = (th / 2 - n / g) / (th - 1) * 31
        return -cv2.remap(Z, cx.astype(np.float32), cy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # undistorted query rebuilt from the rectified window (IMU pose, plane at h)
    W, Hh = int(round(2 * K[0, 2])), int(round(2 * K[1, 2]))
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(Hh, dtype=np.float64))
    rays = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1) @ R.T
    tt = h / rays[..., 2]; nq = rays[..., 0] * tt; eq = rays[..., 1] * tt
    s = meta["gsd_m"]; rx = (eq - meta["east_at_left_edge_m"]) / s - 0.5; ry = (meta["north_at_top_edge_m"] - nq) / s - 0.5
    rect = z["rect"].astype(np.float32); Q = cv2.remap(rect, rx.astype(np.float32), ry.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    qvalid = cv2.remap((rect > 0).astype(np.float32), rx.astype(np.float32), ry.astype(np.float32), cv2.INTER_NEAREST, borderValue=0) > 0.5
    FQ = featq(Q)
    gs = 4; GY, GX = np.mgrid[gs // 2:Hh:gs, gs // 2:W:gs]; GU = GX.astype(np.float64); GV = GY.astype(np.float64)
    m_q = qvalid[GY, GX]
    Kinv = np.linalg.inv(K); dirc = np.stack([uu, vv, np.ones_like(uu)], -1) @ Kinv.T   # full-resolution rays (features are computed on the full rendered image)
    # the object frame of the dumps: (n, e, down) with the origin at the crop centre ground; camera of the IMU pose above the ground point of the dumped H
    gp = z["H"] @ np.r_[z["centre"], 1.0]; gxh, gyh = gp[0] / gp[2], gp[1] / gp[2]
    n0, e0 = (th / 2 - gyh) * g, (gxh - tw / 2) * g
    r3 = R[:, 2]; Cimu = np.array([n0 - h * r3[0] / r3[2], e0 - h * r3[1] / r3[2], -h])
    def render(rv, C):
        Rw = cv2.Rodrigues(rv)[0]; d = dirc @ Rw            # world directions (rows: d_cam @ Rw = Rw^T d)
        zg = np.zeros(d.shape[:2])
        for _ in range(3):
            t = (zg - C[2]) / d[..., 2]; n = C[0] + t * d[..., 0]; e = C[1] + t * d[..., 1]; zg = ground_z(n, e)
        mx = (e / g + tw / 2).astype(np.float32); my = (th / 2 - n / g).astype(np.float32)
        img = cv2.remap(crop, mx, my, cv2.INTER_LINEAR, borderValue=0); ok = (mx > 2) & (my > 2) & (mx < tw - 3) & (my < th - 3)
        return img, ok
    st = math.radians(PR.S_T[PR.band(h)]); sy = math.radians(2.0); sh = 0.03 * h
    # start: 5a MAP tilt / yaw / height from the replay record, position of the IMU camera over the matched ground point
    dmap = np.radians(np.r_[r0["est"]["map"], r0["map_yaw"]])
    Rstart = (R @ cv2.Rodrigues(dmap)[0]).T          # world->camera
    p0 = np.r_[cv2.Rodrigues(Rstart)[0].ravel(), Cimu[0], Cimu[1], -r0["hmap"]]
    wts = np.ones(m_q.sum())
    def resid(p, wts):
        img, ok = render(p[:3], p[3:6])
        FM = PR.desc(img)
        GYs, GXs = GY[m_q], GX[m_q]
        rr = (FQ[GYs, GXs] - FM[GYs, GXs]) * (ok[GYs, GXs][:, None]) * wts[:, None]
        d = cv2.Rodrigues(R.T @ cv2.Rodrigues(p[:3])[0].T)[0].ravel()
        return np.r_[rr.ravel() / 0.15, d[0] / st, d[1] / st, d[2] / sy, (-p[5] - h) / sh]
    p = p0.copy(); nfev = 0
    for it in range(2):
        sol = least_squares(resid, p, args=(wts,), method="trf", x_scale="jac", diff_step=1e-5, max_nfev=30)
        p = sol.x; nfev += sol.nfev
        rr = resid(p, np.ones_like(wts))[:-4].reshape(-1, 4); a = np.linalg.norm(rr, axis=1); wts = np.minimum(1.0, 2.0 / np.maximum(a, 1e-6)) ** 0.5
    dden = np.degrees(cv2.Rodrigues(R.T @ cv2.Rodrigues(p[:3])[0].T)[0].ravel())
    return dict(name=name, h=h, T=r0["T"], map=r0["est"]["map"], dense=dden[:2].tolist(), dem3d=r0["est"]["dem3d"], hdense=float(-p[5]), sec=time.time() - t0, nfev=int(nfev), npts=int(m_q.sum()))


if __name__ == "__main__":
    from multiprocessing import Pool
    files = sorted(glob.glob(PR.D + "/*.npz"))
    files = [f for f in files if os.path.basename(f)[:-4] in REC and REC[os.path.basename(f)[:-4]]["h"] >= 350]
    import random; random.Random(1).shuffle(files); files = files[:N]
    with Pool(int(os.environ.get("PROCS", 46))) as pool:
        out = [o for o in pool.map(one, files) if o]
    json.dump(out, open(OUT + "_dense.json", "w"))
    rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    for k in ("dem3d", "map", "dense"):
        E = np.array([np.array(o[k]) - o["T"] for o in out]); print("%s >= 350 m (n %d): %-6s tilt error x %.2f y %.2f deg" % (SET, len(out), k, rsd(E[:, 0]), rsd(E[:, 1])))
    print("dense: %.1f s per frame (CPU, one core), %d function evaluations, %d grid points" % (np.median([o["sec"] for o in out]), np.median([o["nfev"] for o in out]), np.median([o["npts"] for o in out])))
