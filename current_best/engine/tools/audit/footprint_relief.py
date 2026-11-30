"""Uneven ground inside one frame, on REAL terrain (GLO-30), simulated flights (audit 19 Nov, terrain T5).
Random frame centres on a real DEM tile; heights 100-3000 m above the take-off point; take-off = ground at a random point within 3 km (alt is above take-off).
Camera 320 x 256, fx = 200, near-nadir. Over each footprint (grid 21 x 17 of DEM samples):
  point_err  = |agl(centre point) / agl(footprint mean) - 1|  (scale error of the CURRENT v2 crop scale: one DEM sample at the tile centre; centre offset up to tile/2 included)
  mean_err   = |agl(footprint mean around the tile centre) / agl(true footprint mean) - 1|   (proposed: footprint-mean height around the candidate centre)
  alt_err    = |alt / agl(footprint mean) - 1|  (no DEM at all)
  parallax   = residual relief after a best-fit plane (a homography absorbs any plane), in image pixels: dz * tan(view angle) * fx / agl; RMS and p95 over the footprint
Usage: python footprint_relief.py DEM.tif OUT.json"""
import json, sys, numpy as np, rasterio
src = rasterio.open(sys.argv[1]); A = src.read(1).astype(np.float64); T = src.transform
H_, W_ = A.shape
m_per_deg = 111320.0; lat0 = T.f - H_ / 2 * (-T.e); mlon = m_per_deg * np.cos(np.radians(lat0))
px_m_y, px_m_x = -T.e * m_per_deg, T.a * mlon
def z(xm, ym):  # metres east / north from the tile's top-left corner -> bilinear DEM
    c = xm / px_m_x - 0.5; r = -ym / px_m_y - 0.5
    c = np.clip(c, 0, W_ - 2); r = np.clip(r, 0, H_ - 2); c0 = np.floor(c).astype(int); r0 = np.floor(r).astype(int); fx = c - c0; fy = r - r0
    return A[r0, c0] * (1 - fx) * (1 - fy) + A[r0, c0 + 1] * fx * (1 - fy) + A[r0 + 1, c0] * (1 - fx) * fy + A[r0 + 1, c0 + 1] * fx * fy
rng = np.random.default_rng(7); FX = 200.0
res = {}
for h in (100, 300, 1000, 2000, 3000):
    out = []
    while len(out) < 400:
        X = rng.uniform(8000, W_ * px_m_x - 8000); Y = -rng.uniform(8000, H_ * px_m_y - 8000)
        a = rng.uniform(0, 2 * np.pi); d = rng.uniform(0, 3000)
        zt = z(X + d * np.cos(a), Y + d * np.sin(a))
        if zt < 1:   # sea
            continue
        zc_cam = zt + h
        w, hh = 320 / FX * h, 256 / FX * h  # footprint (m), nadir approx
        gx, gy = np.meshgrid(np.linspace(-w / 2, w / 2, 21), np.linspace(-hh / 2, hh / 2, 17))
        Z = z(X + gx, Y + gy)
        if (Z < 1).mean() > 0.2 or zc_cam - Z.max() < 0.2 * h:  # mostly sea, or terrain reaching the camera
            continue
        agl_true = zc_cam - Z.mean()
        tile = max(250.0, 0.6 * w)  # candidate tile spacing ~ footprint; its centre is up to tile/2 from the frame centre
        ox, oy = rng.uniform(-tile / 2, tile / 2, 2)
        z_pt = z(X + ox, Y + oy)
        Zm = z(X + ox + gx, Y + oy + gy).mean()
        P = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)]; coef, *_ = np.linalg.lstsq(P, Z.ravel(), rcond=None); resid = Z.ravel() - P @ coef
        tanv = np.hypot(gx, gy).ravel() / agl_true
        par = np.abs(resid) * tanv * FX / agl_true
        out.append(dict(point_err=abs((zc_cam - z_pt) / agl_true - 1), mean_err=abs((zc_cam - Zm) / agl_true - 1), alt_err=abs(h / agl_true - 1),
                        par_rms=float(np.sqrt((par ** 2).mean())), par_p95=float(np.percentile(par, 95)), relief=float(Z.max() - Z.min())))
    s = {k: [o[k] for o in out] for k in out[0]}
    q = lambda v, p: round(float(np.percentile(v, p)), 4)
    res[h] = {k: dict(p50=q(v, 50), p90=q(v, 90), p99=q(v, 99)) for k, v in s.items()}
    res[h]["frac_point_err_gt_10pct"] = round(float(np.mean(np.array(s["point_err"]) > 0.10)), 3)
    res[h]["frac_mean_err_gt_10pct"] = round(float(np.mean(np.array(s["mean_err"]) > 0.10)), 3)
    res[h]["frac_alt_err_gt_10pct"] = round(float(np.mean(np.array(s["alt_err"]) > 0.10)), 3)
    res[h]["frac_par_p95_gt_4px"] = round(float(np.mean(np.array(s["par_p95"]) > 4)), 3)
    print(h, json.dumps(res[h]), flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
