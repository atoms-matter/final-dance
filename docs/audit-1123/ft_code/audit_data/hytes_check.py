"""Step 2 checks (24 Nov, read-only).
(a) Parallax: on hif_best gt/*.npz (per-pixel ground truth E, N, height of the render), fit a homography from UNDISTORTED pixels to (E, N) and measure the
residual in pixels (metres / gsd). Real perspective parallax from relief makes the residual grow with relief / height; a flat warp gives ~0.
(b) Relief per candidate eval set: the line's mosaic height layer under each frame's footprint (p95 - p5), relief / height."""
import glob, json, os, csv, math, random, re, sys
import numpy as np, cv2, rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
S = "/scratch/yashm.iitp/"
cam = json.load(open(S + "sat2drone_final/hytes2boson/configs/camera_dev.json"))
K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1.0]]); dist = np.array(cam["dist"], float)
rng = random.Random(4)
files = sorted(glob.glob(S + "hif_best/*/*/gt/*.npz")); rng.shuffle(files)
rows = []
for f in files[:120]:
    z = np.load(f); v = z["valid"]
    if v.mean() < 0.9: continue
    H_, W_ = v.shape; yy, xx = np.mgrid[4:H_:8, 4:W_:8]; m = v[yy, xx]
    px = np.c_[xx[m], yy[m]].astype(np.float64)
    und = cv2.undistortPoints(px.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    utm = z["utm"][yy, xx][m]
    Hm, _ = cv2.findHomography(und, utm[:, :2], 0)
    pr = cv2.perspectiveTransform(und.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    rng_m = z["range_m"][yy, xx][m]; h = float(np.median(rng_m))   # ~ height for near-nadir
    gsd = h / cam["fx"]
    res_px = np.hypot(*(pr - utm[:, :2]).T) / gsd
    zz = utm[:, 2]; rel = float(np.percentile(zz, 95) - np.percentile(zz, 5))
    rows.append((h, rel, rel / h, float(np.median(res_px)), float(np.percentile(res_px, 95))))
R = np.array(rows)
print("(a) parallax, hif_best renders: %d frames | homography residual (px) median of medians %.2f, of p95 %.2f" % (len(R), np.median(R[:, 3]), np.median(R[:, 4])))
for lo, hi in ((0, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 9)):
    sel = (R[:, 2] >= lo) & (R[:, 2] < hi)
    if sel.sum(): print("    relief/height %.2f-%.2f: n %3d | relief median %5.0f m | residual p95 median %.2f px" % (lo, hi, sel.sum(), np.median(R[sel, 1]), np.median(R[sel, 4])))
print("    Spearman(residual p95, relief/height) %+.2f" % np.corrcoef(np.argsort(np.argsort(R[:, 4])), np.argsort(np.argsort(R[:, 2])))[0, 1])
# (b) relief per eval set from mosaics
mos = {}
for p in glob.glob(S + "hif_strips/out/*/mosaics/*.tif") + glob.glob(S + "ideaforge_mosaics1204/mosaics_filled/*.tif"):
    mos.setdefault(os.path.basename(p)[:-4], p)
SETS = S + "full_v/eval/sets/"
cand = ["hif_HillerMountains", "hif_WinelandsBox2ZA_tc", "mt_test_TankwaKarooLVISBoxZA_20231113_58b5_h2250_s0", "mt_test_TankwaKarooLVISBoxZA_20231113_89aa_h2750_s0",
        "mt_val_DeHoopBox6ZA_20231030_25fe_h2750_s0", "hif_SwartbergBox7ZA_tc", "20140703t172752_CanyonLands_tc", "20231109t121336_AgulhasBox5ZA_tc", "20231109t121532_AgulhasBox5ZA_tc",
        "20150427t171046_MeteorCrater_tc", "mt_test_old_20140706174057", "mt_test_20231113t131047_TankwaKarooLVISBoxZA_s0", "mt_test_20231025t134650_TheewatersHytesCalZA_s0",
        "mt_val_20231030t113908_DeHoopBox6ZA_s0", "mt_test_20210804t125801_SuffolkGB_s0"]
for s in cand:
    if not os.path.isdir(SETS + s): print("(b) %-55s missing" % s); continue
    md = list(csv.DictReader(open(SETS + s + "/metadata.csv")))
    fn = md[0]["filename"]
    key = None
    for k in sorted(mos, key=len, reverse=True):
        if k in fn or k.replace("_Segment01", "") in fn or fn.startswith(k[:30]):
            key = k; break
    if key is None:
        m = re.search(r"(20\d{6}t\d{6})_([A-Za-z0-9]+)", s + " " + fn)
        if m: key = next((k for k in mos if m.group(1) in k), None)
    if key is None: print("(b) %-55s no mosaic for %s" % (s, fn[:60])); continue
    d = rasterio.open(mos[key]); tr = Transformer.from_crs("EPSG:4326", d.crs, always_xy=True); bi = list(d.descriptions).index("height") + 1
    rel, rr, hs = [], [], []
    for r in md[::max(1, len(md) // 40)]:
        x, y = tr.transform(float(r["lon_gtruth"]), float(r["lat_gtruth"])); h = float(r["alt"]); side = 320 * h / float(r["cam_fx"])
        a = d.read(bi, window=from_bounds(x - side / 2, y - side / 2, x + side / 2, y + side / 2, d.transform), boundless=True, fill_value=np.nan).astype(float)
        a = a[np.isfinite(a)]
        if a.size < 20: continue
        q = float(np.percentile(a, 95) - np.percentile(a, 5)); rel.append(q); rr.append(q / h); hs.append(h)
    if not rel: print("(b) %-55s mosaic %s: no coverage" % (s, key)); continue
    print("(b) %-55s n %4d h med %5.0f | relief med %4.0f m p90 %4.0f | relief/h med %.3f -> %s | mosaic %s | takeoff %s" % (s, len(md), np.median(hs), np.median(rel), np.percentile(rel, 90), np.median(rr),
          "HILLY" if np.median(rr) >= 0.05 else "flat", key[:40], md[0]["alt_takeoff_pt_dem"]))
