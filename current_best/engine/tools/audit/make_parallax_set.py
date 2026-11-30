"""Semi-real parallax stress set (audit 19 Nov, terrain T5): real dev2 frames warped by REAL rugged relief (GLO-30 Western Ghats, N19 E073).
Per frame (seed = filename hash): a random land patch of the Ghats DEM the size of the frame's footprint (alt x 320 / fx by alt x 256 / fx); the best-fit plane is removed
(a homography absorbs any plane, and the plane's mean height would only change the scale, which the DEM test covers), leaving the relief that a planar match cannot model.
A ground point dz above the plane sits closer to the camera, so it appears at radius r (1 + dz / h) from the image centre (nadir approximated by the principal point).
The output pixel p shows the source pixel c + (p - c) / (1 + dz(p) / h). Metadata unchanged. Writes OUT/images/*.png + OUT/metadata.csv (copy) + OUT/parallax_stats.json.
Usage: python make_parallax_set.py DEM.tif SRC_SET_DIR KEYS.txt OUT_DIR"""
import csv, hashlib, json, os, shutil, sys
import cv2, numpy as np, rasterio
dem_p, src_dir, keys_p, out = sys.argv[1:5]
A = rasterio.open(dem_p).read(1).astype(np.float64); H_, W_ = A.shape
lat0 = 19.5; px_y = 111320.0 / 3600; px_x = 111320.0 * np.cos(np.radians(lat0)) / 3600
def z(xm, ym):
    c = np.clip(xm / px_x, 0, W_ - 2); r = np.clip(ym / px_y, 0, H_ - 2); c0 = np.floor(c).astype(int); r0 = np.floor(r).astype(int); fx = c - c0; fy = r - r0
    return A[r0, c0] * (1 - fx) * (1 - fy) + A[r0, c0 + 1] * fx * (1 - fy) + A[r0 + 1, c0] * (1 - fx) * fy + A[r0 + 1, c0 + 1] * fx * fy
os.makedirs(f"{out}/images", exist_ok=True)
M = {r["filename"]: r for r in csv.DictReader(open(f"{src_dir}/metadata.csv"))}
keys = [l.strip() for l in open(keys_p) if l.strip()]
stats = {}
for k in keys:
    m = M[k]; h = float(m["alt"]) + float(m["alt_takeoff_pt_dem"] or 0) - 191.0 if False else float(m["alt"])
    fx, cx, cy = float(m["cam_fx"]), float(m["cam_cx"]), float(m["cam_cy"])
    img = cv2.imread(f"{src_dir}/images/{k}", cv2.IMREAD_UNCHANGED); hh, ww = img.shape[:2]
    rng = np.random.default_rng(int(hashlib.sha256(k.encode()).hexdigest(), 16) % 2**32)
    u, v = np.meshgrid(np.arange(ww, dtype=np.float64), np.arange(hh, dtype=np.float64))
    gx, gy = (u - cx) / fx * h, (v - cy) / fx * h
    for _ in range(200):
        X = rng.uniform(5000, W_ * px_x - 5000); Y = rng.uniform(5000, H_ * px_y - 5000); a = rng.uniform(0, 2 * np.pi)
        rx, ry = gx * np.cos(a) - gy * np.sin(a), gx * np.sin(a) + gy * np.cos(a)
        Z = z(X + rx, Y + ry)
        if (Z < 1).mean() < 0.05:
            break
    P = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)]; coef, *_ = np.linalg.lstsq(P, Z.ravel(), rcond=None)
    dz = (Z.ravel() - P @ coef).reshape(Z.shape)
    f = 1.0 / (1.0 + np.clip(dz / h, -0.5, 0.5))
    mx = (cx + (u - cx) * f).astype(np.float32); my = (cy + (v - cy) * f).astype(np.float32)
    w = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    cv2.imwrite(f"{out}/images/{k}", w)
    disp = np.hypot(u - mx, v - my)
    stats[k] = dict(alt=h, relief_resid_rms_m=round(float(dz.std()), 2), disp_px_p50=round(float(np.median(disp)), 2), disp_px_p95=round(float(np.percentile(disp, 95)), 2))
shutil.copy(f"{src_dir}/metadata.csv", f"{out}/metadata.csv")
json.dump(stats, open(f"{out}/parallax_stats.json", "w"), indent=0)
d95 = sorted(s["disp_px_p95"] for s in stats.values())
print(f"{len(stats)} frames; displacement p95 per frame: median {d95[len(d95)//2]:.2f} px, 90th pct {d95[int(len(d95)*0.9)]:.2f} px, max {d95[-1]:.2f} px")
