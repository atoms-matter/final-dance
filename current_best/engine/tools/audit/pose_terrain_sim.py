"""Image pose over hilly ground [REAL DEM, SIMULATED FRAMES] (audit 19 Nov, pose P5 / item 4).
Real GLO-30 relief (Western Ghats N19 E073, and dev2's flat tile for contrast). Camera 320 x 256, fx 202, tilt drawn like dev2 (|tilt| median ~7 deg), height 300 / 1000 / 2000 m above
the ground under the camera. Correspondences: a grid of image points ray-cast onto the TRUE DEM surface; the map position of each = its true (n, e) (the orthophoto); image noise
1 px iid. Pose solved by (a) planar PnP on a level plane (what a homography / planar PnP assumes), (b) 3D PnP with the DEM height of every point (DEM error: 3 m random + a
smooth 5 m bias field), (c) 3D PnP with the DEM shifted 30 m horizontally (DEM / map misregistration). Reported: tilt error and camera-position error."""
import json, math, sys
import cv2, numpy as np, rasterio
def load(p):
    A = rasterio.open(p).read(1).astype(np.float64); return A
def sampler(A):
    H_, W_ = A.shape; px = 111320.0 / 3600 * math.cos(math.radians(19.5)); py = 111320.0 / 3600
    def z(e, n):
        c = np.clip(e / px, 0, W_ - 2); r = np.clip(n / py, 0, H_ - 2); c0 = np.floor(c).astype(int); r0 = np.floor(r).astype(int); fx = c - c0; fy = r - r0
        return A[r0, c0] * (1 - fx) * (1 - fy) + A[r0, c0 + 1] * fx * (1 - fy) + A[r0 + 1, c0] * (1 - fx) * fy + A[r0 + 1, c0 + 1] * fx * fy
    return z, W_ * px, H_ * py
K = np.array([[202.0, 0, 160], [0, 202.0, 128], [0, 0, 1]])
def run(path, label, rng):
    A = load(path); z, We, Hn = sampler(A); out = {}
    u, v = np.meshgrid(np.linspace(8, 312, 20), np.linspace(8, 248, 16)); uv = np.c_[u.ravel(), v.ravel()]
    rays_c = np.c_[(uv[:, 0] - 160) / 202.0, (uv[:, 1] - 128) / 202.0, np.ones(len(uv))]
    for h in (300, 1000, 2000):
        rows = []
        while len(rows) < 150:
            E0, N0 = rng.uniform(6000, We - 6000), rng.uniform(6000, Hn - 6000)
            g0 = z(np.array([E0]), np.array([N0]))[0]
            if g0 < 1: continue
            tilt = rng.normal(0, 6, 2); yaw = rng.uniform(0, 360)
            # camera->world (world = E, N, Up); camera looks down: base maps camera z to -Up
            base = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
            Rz = cv2.Rodrigues(np.array([0, 0, math.radians(yaw)]))[0]; Rt = cv2.Rodrigues(np.radians([tilt[0], tilt[1], 0]))[0]
            Rc2w = Rz @ base @ Rt; C = np.array([E0, N0, g0 + h])
            d = rays_c @ Rc2w.T; t = (C[2] - g0) / -d[:, 2]
            for _ in range(8):  # ray-cast onto the DEM surface
                P = C + t[:, None] * d; zz = z(P[:, 0], P[:, 1]); t = (C[2] - zz) / -d[:, 2]
            P = C + t[:, None] * d; P[:, 2] = z(P[:, 0], P[:, 1])
            if np.any(t <= 0) or np.ptp(P[:, 2]) > 0.8 * h: continue
            img = uv + rng.normal(0, 1.0, uv.shape)
            ref = P.mean(0); W0 = P - ref
            def solve(obj):
                Rw2c_init = Rc2w.T; rv0, _ = cv2.Rodrigues(Rw2c_init); tv0 = -Rw2c_init @ (C - ref)
                ok, rv, tv = cv2.solvePnP(obj, img, K, None, rv0, tv0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                Rw2c, _ = cv2.Rodrigues(rv); Ce = -Rw2c.T @ tv.ravel() + ref
                dR = cv2.Rodrigues(Rc2w.T @ Rw2c.T)[0].ravel(); return math.degrees(math.hypot(dR[0], dR[1])), float(np.hypot(*(Ce - C)[:2]))
            planar = W0.copy(); planar[:, 2] = 0.0
            demn = W0.copy(); bias = 5 * math.sin(E0 / 900.0) * math.cos(N0 / 700.0); demn[:, 2] = W0[:, 2] + rng.normal(0, 3, len(W0)) + bias
            shift = W0.copy(); shift[:, 2] = z(P[:, 0] + 30, P[:, 1]) - ref[2]
            rows.append(dict(relief=float(np.ptp(P[:, 2])), slope=float(np.degrees(np.arctan(np.linalg.lstsq(np.c_[W0[:, :2], np.ones(len(W0))], W0[:, 2], rcond=None)[0][:2].__abs__().max()))),
                             planar=solve(planar), dem=solve(demn), dem_shift30=solve(shift)))
        med = lambda k, i: float(np.median([r[k][i] for r in rows]))
        out[h] = dict(relief_m=float(np.median([r["relief"] for r in rows])), plane_slope_deg=float(np.median([r["slope"] for r in rows])),
                      **{f"{k}_tilt_err_deg": round(med(k, 0), 3) for k in ("planar", "dem", "dem_shift30")}, **{f"{k}_pos_err_m": round(med(k, 1), 1) for k in ("planar", "dem", "dem_shift30")})
        print(label, h, out[h], flush=True)
    return out
rng = np.random.default_rng(3)
res = dict(ghats=run("data/Copernicus_DSM_COG_10_N19_00_E073_00_DEM.tif", "ghats", rng), dev2_flat=run("data/Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif", "dev2", rng))
json.dump(res, open("pose/terrain_sim.json", "w"), indent=1)
