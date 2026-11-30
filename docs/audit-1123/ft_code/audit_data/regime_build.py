"""Step 2 build (24 Nov): held-out HyTES regime sets, made dev2-like, with a per-site DEM (the renderer's own height layer at 30 m = best case, and a
mismatched copy), consistent take-off / alt, and attitude / height noise levels 0, A, B.  regime_build.py  [smoke]
Out: /scratch/yashm.iitp/hif_fine_v1/regime_1124/<set>/ {images_deg/, images -> clean originals, metadata_L0|LA|LB.csv, dem/dem.tif, dem_mm/dem.tif, info.json}
     regime_1124/fidelity.txt (degraded vs dev2 image statistics per band)."""
import csv, glob, gzip, hashlib, json, math, os, sys, collections
import numpy as np, cv2, rasterio
from rasterio.windows import from_bounds
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.transform import from_origin
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt, gaussian_filter

S = "/scratch/yashm.iitp/"; SETS = S + "full_v/eval/sets/"; OUT = S + "hif_fine_v1/regime_1124/"
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
N_PER = 60
SEL = [  # (set, regime) fixed in AUDIT_1123 (24 Nov): held-out stage-0 dev / test sites, corrected truth, own mosaic, no `halves` renders
    ("hif_SwartbergBox7ZA_tc", "2-3km hilly"), ("hif_WinelandsBox2ZA_tc", "2-3km hilly"), ("mt_test_TankwaKarooLVISBoxZA_20231113_89aa_h2750_s0", "2-3km hilly"),
    ("mt_val_20231030t135315_DeHoopBox6ZA_s0", "2-3km hilly"),
    ("mt_test_TankwaKarooLVISBoxZA_20231113_7a50_h2250_s0", "2-3km flat"), ("mt_val_DeHoopBox6ZA_20231030_25fe_h2750_s0", "2-3km flat"),
    ("mt_train_20231029t122253_TheewatersBox23ZA_s0", "2-3km flat"), ("mt_val_20231026t124346_LangebaanBox9ZA_s0", "2-3km flat"),
    ("hif_HillerMountains", "1-2km hilly"), ("mt_test_20231025t134650_TheewatersHytesCalZA_s0", "1-2km hilly"), ("mt_test_20231025t135824_TheewatersHytesCalZA_s0", "1-2km hilly"),
    ("mt_test_20231113t131047_TankwaKarooLVISBoxZA_s0", "1-2km flat"), ("mt_train_old_20210524205329_s0", "1-2km flat"), ("mt_test_old_20230621103516_s0", "1-2km flat"),
    ("mt_train_old_20230622114838_s0", "1-2km flat"),
    ("mt_test_20210804t125801_SuffolkGB_s0", "<1km flat"), ("mt_test_NBakersfieldPipeline_20140707_67da_h750_s0", "<1km flat"), ("mt_train_20210526t225210_ImperialCA_s0", "<1km flat")]
if SMOKE:
    SEL = SEL[:1] + SEL[8:9]
LEVELS = {"L0": (0.0, 0.0, 0.0, 0.0), "LA": (0.6, 0.5, 2.0, 0.03), "LB": (1.2, 1.3, 5.0, 0.10)}   # per-frame tilt sd per axis, mount, yaw sd (deg), height sd (fraction)
BANDS = [(0, 1000), (1000, 2000), (2000, 3300)]
band = lambda h: next(i for i, b in enumerate(BANDS) if b[0] <= h < b[1])
mos = {}
for p in glob.glob(S + "hif_strips/out/*/mosaics/*.tif") + glob.glob(S + "ideaforge_mosaics1204/mosaics_filled/*.tif") + glob.glob(S + "ideaforge_data_update_post_midterm/strips/out/*/mosaics/*.tif"):
    mos.setdefault(os.path.basename(p)[:-4], p)
segs = {r["source"]: r for r in csv.DictReader(open(S + "hif_fine_v1/stage0/segments_v2.csv"))}
MAN = {}
for r in csv.DictReader(open(S + "ideaforge_hytes_finetune/manifest.csv")):
    MAN[r["filename"]] = (float(r["alt"]), float(r["alt_takeoff_pt_dem"] or 0), float(r["agl_m"]))


def u(key, salt):
    return int(hashlib.sha256(("%s:%s" % (salt, key)).encode()).hexdigest()[:12], 16) / 16 ** 12


def gauss(key, salt):   # deterministic N(0, 1) per (key, salt)
    a, b = max(u(key, salt + "a"), 1e-12), u(key, salt + "b")
    return math.sqrt(-2 * math.log(a)) * math.cos(2 * math.pi * b)


def stretch(raw):
    f = raw.astype(np.float32); lo, hi = np.percentile(f, (1, 99)); return np.clip((f - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)


def lap_sd(s):
    return float(cv2.Laplacian(s.astype(np.float64), cv2.CV_64F).std() / (s.std() + 1e-9))


def colfpn(s):
    r = s - cv2.medianBlur(s.astype(np.float32), 3); sd = r.std() + 1e-9; return float(r.mean(0).std() / sd)


def vig(s):
    h, w = s.shape; ch, cw = int(h * .15), int(w * .15); c = np.concatenate([s[:ch, :cw].ravel(), s[:ch, -cw:].ravel(), s[-ch:, :cw].ravel(), s[-ch:, -cw:].ravel()])
    return float(c.mean() / max(s[int(h * .35):h - int(h * .35), int(w * .35):w - int(w * .35)].mean(), 1e-6))


def grad(s):
    gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3); return float(np.mean(np.hypot(gx, gy)))


# ---------------- dev2 statistics (images only, no scores)
dev = list(csv.DictReader(open(S + "audit_1121/dev2/sets/metadata.csv")))
D2 = [(stretch(cv2.imread(S + "audit_1121/dev2/sets/images/" + r["filename"], cv2.IMREAD_UNCHANGED)), float(r["alt"])) for r in dev]
Vd = np.median(np.stack([s - np.median(s) for s, _ in D2]), 0).astype(np.float32)                        # dev2 mean pattern: vignette, columns, obstruction
T = {b: {k: float(np.median([f(s) for s, h in D2 if band(h) == b])) for k, f in (("lap", lap_sd), ("col", colfpn), ("vig", vig), ("grad", grad))} for b in range(len(BANDS))}
print("dev2 targets per band", {BANDS[b]: {k: round(v, 3) for k, v in T[b].items()} for b in T}, flush=True)

# ---------------- collect frames of the selected sets
sets = []
for name, reg in SEL:
    md = list(csv.DictReader(open(SETS + name + "/metadata.csv")))
    idx = np.unique(np.linspace(0, len(md) - 1, min(N_PER, len(md))).round().astype(int)); md = [md[i] for i in idx]
    sets.append((name, reg, md))
Hraw = [(stretch(cv2.imread(SETS + n + "/images/" + r["filename"], cv2.IMREAD_UNCHANGED)), float(r["alt"])) for n, _, md in sets for r in md[::3]]
Vh = gaussian_filter(np.median(np.stack([s - np.median(s) for s, _ in Hraw]), 0), 6).astype(np.float32)   # HyTES (d1 sensor model) mean pattern, smooth


def degrade(s, sigma, colsd=0.0, key="x"):
    g = cv2.GaussianBlur(s, (0, 0), sigma) if sigma > 0.05 else s
    g = g - Vh + Vd
    if colsd > 0:   # per-frame column offsets (dev2's column pattern changes from frame to frame, so its median pattern does not carry it)
        rc = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)); g = g + rc.normal(0, colsd, g.shape[1])[None, :].astype(np.float32)
    return np.clip(g, 0, 1).astype(np.float32)


SIG = {}
for b in range(len(BANDS)):
    smp = [s for s, h in Hraw if band(h) == b][:60]
    if not smp: SIG[b] = 0.0; continue
    best = min(((abs(np.median([lap_sd(degrade(s, sg)) for s in smp]) - T[b]["lap"]), sg) for sg in (0, 0.3, 0.5, 0.7, 0.9, 1.1, 1.4, 1.8, 2.2, 2.7)))
    SIG[b] = best[1]
COL = {}
for b in range(len(BANDS)):
    smp = [s for s, h in Hraw if band(h) == b][:60]
    if not smp: COL[b] = 0.0; continue
    COL[b] = min(((abs(np.median([colfpn(degrade(s, SIG[b], c, str(i))) for i, s in enumerate(smp)]) - T[b]["col"]), c) for c in (0, 0.002, 0.004, 0.006, 0.008, 0.01, 0.013, 0.016, 0.02, 0.025, 0.03)))[1]
print("blur sigma per band (px)", {BANDS[b]: SIG[b] for b in SIG}, "| column offset sd per band", {BANDS[b]: COL[b] for b in COL}, flush=True)

# ---------------- per set: DEM, metadata variants, degraded images
os.makedirs(OUT, exist_ok=True)
fid = collections.defaultdict(list)
for name, reg, md in sets:
    od = OUT + name + "/"; os.makedirs(od + "images_deg", exist_ok=True); os.makedirs(od + "dem", exist_ok=True); os.makedirs(od + "dem_mm", exist_ok=True)
    if not os.path.exists(od + "images"): os.symlink(SETS + name + "/images", od + "images")
    fn0 = md[0]["filename"]
    key = next((k for k in sorted(mos, key=len, reverse=True) if fn0.startswith(k) or k in fn0), None)
    src = rasterio.open(mos[key]); bi = list(src.descriptions).index("height") + 1
    z = src.read(bi).astype(np.float64); holes = ~np.isfinite(z)
    if holes.any():
        z = z[tuple(distance_transform_edt(holes, return_distances=False, return_indices=True))]
    # 30 m block mean in the mosaic's UTM grid, then to EPSG:4326 over the set's extent + 6 km
    k30 = max(1, int(round(30.0 / src.res[0])))
    H2, W2 = z.shape[0] // k30, z.shape[1] // k30
    z30 = z[:H2 * k30, :W2 * k30].reshape(H2, k30, W2, k30).mean((1, 3)).astype(np.float32)
    t30 = rasterio.Affine(src.transform.a * k30, 0, src.transform.c, 0, src.transform.e * k30, src.transform.f)
    lats = [float(r["lat_gtruth"]) for r in md]; lons = [float(r["lon_gtruth"]) for r in md]
    pad = 6000 / 111320.0
    west, east = min(lons) - pad / math.cos(math.radians(np.mean(lats))), max(lons) + pad / math.cos(math.radians(np.mean(lats)))
    south, north = min(lats) - pad, max(lats) + pad
    res = 30.0 / 111320.0; Wd, Hd = int((east - west) / res) + 1, int((north - south) / res) + 1
    dst_t = from_origin(west, north, res, res); dst = np.full((Hd, Wd), np.nan, np.float32)
    reproject(z30, dst, src_transform=t30, src_crs=src.crs, dst_transform=dst_t, dst_crs="EPSG:4326", resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    dh = ~np.isfinite(dst)
    if dh.all(): print(name, "DEM: no overlap"); continue
    if dh.any(): dst = dst[tuple(distance_transform_edt(dh, return_distances=False, return_indices=True))]
    prof = dict(driver="GTiff", height=Hd, width=Wd, count=1, dtype="float32", crs="EPSG:4326", transform=dst_t, nodata=-9999.0, compress="deflate")
    with rasterio.open(od + "dem/dem.tif", "w", **prof) as w_: w_.write(dst, 1)
    rs = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
    field = gaussian_filter(rs.normal(0, 1, dst.shape), 1500 / 30.0); field *= 15.0 / max(field.std(), 1e-9)   # +-15 m smooth error, 1.5 km correlation length
    with rasterio.open(od + "dem_mm/dem.tif", "w", **prof) as w_: w_.write((dst + field).astype(np.float32), 1)
    def g_at(lat, lon):
        c, r_ = ~dst_t * (lon, lat); c, r_ = int(np.clip(c, 0, Wd - 1)), int(np.clip(r_, 0, Hd - 1)); return float(dst[r_, c])
    # truth: line shift where the set has no corrected copy
    shift = (0.0, 0.0)
    if not name.endswith(("_s0", "_tc")):
        sg = segs.get(key)
        shift = (float(sg["line_e_m"]), float(sg["line_n_m"])) if sg and sg.get("seg_ok") == "True" else (0.0, 0.0)
    # camera height: renderer truth (manifest alt above its take-off) where joinable, else set metadata
    camz, how = [], collections.Counter()
    for r in md:
        m = MAN.get(r["filename"])
        if m: camz.append(m[1] + m[0]); how["manifest"] += 1
        elif float(r["alt_takeoff_pt_dem"] or 0) != 0: camz.append(float(r["alt_takeoff_pt_dem"]) + float(r["alt"])); how["set takeoff+alt"] += 1
        else: camz.append(g_at(float(r["lat_gtruth"]), float(r["lon_gtruth"])) + float(r["alt"])); how["set alt as agl"] += 1
    T0 = g_at(float(md[0]["lat_gtruth"]), float(md[0]["lon_gtruth"]))
    agl_chk = [cz - g_at(float(r["lat_gtruth"]), float(r["lon_gtruth"])) for cz, r in zip(camz, md)]
    mount = {}
    for lv, (st, mt, ys, hs) in LEVELS.items():
        ang = 2 * math.pi * u(name, "mountdir"); mount[lv] = (mt * math.cos(ang), mt * math.sin(ang))
        rows = []
        for r, cz in zip(md, camz):
            q = dict(r); f = r["filename"]
            if shift != (0.0, 0.0):
                q["lat_gtruth"] = repr(float(r["lat_gtruth"]) + shift[1] / 111320.0); q["lon_gtruth"] = repr(float(r["lon_gtruth"]) + shift[0] / (111320.0 * math.cos(math.radians(float(r["lat_gtruth"])))))
            alt_true = cz - T0
            q["alt_takeoff_pt_dem"] = "%.2f" % T0
            q["alt"] = "%.2f" % (alt_true * (1 + hs * gauss(f, "h")))
            q["pitch"] = "%.4f" % (float(r["pitch"]) + st * gauss(f, "p") + mount[lv][0])
            q["roll"] = "%.4f" % (float(r["roll"]) + st * gauss(f, "r") + mount[lv][1])
            q["yaw"] = "%.4f" % ((float(r["yaw"]) + ys * gauss(f, "y")) % 360.0)
            q["alt_true"] = "%.2f" % alt_true
            rows.append(q)
        with open(od + "metadata_%s.csv" % lv, "w", newline="") as fh:
            w_ = csv.DictWriter(fh, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)
    for r in md:
        raw = cv2.imread(SETS + name + "/images/" + r["filename"], cv2.IMREAD_UNCHANGED)
        s = stretch(raw); b = band(float(r["alt"])); dg = degrade(s, SIG[b], COL[b], r["filename"])
        cv2.imwrite(od + "images_deg/" + r["filename"], np.clip(dg * 2000 + 20000, 0, 65535).astype(np.uint16))
        fid[b].append((lap_sd(dg), colfpn(dg), vig(dg), grad(dg), lap_sd(s), colfpn(s), vig(s), grad(s)))
    relief = [float(np.percentile(dst[max(0, int((~dst_t * (float(r["lon_gtruth"]), float(r["lat_gtruth"])))[1]) - 15):int((~dst_t * (float(r["lon_gtruth"]), float(r["lat_gtruth"])))[1]) + 15,
                                       max(0, int((~dst_t * (float(r["lon_gtruth"]), float(r["lat_gtruth"])))[0]) - 15):int((~dst_t * (float(r["lon_gtruth"]), float(r["lat_gtruth"])))[0]) + 15], 95)
                    - np.percentile(dst[max(0, int((~dst_t * (float(r["lon_gtruth"]), float(r["lat_gtruth"])))[1]) - 15):int((~dst_t * (float(r["lon_gtruth"]), float(r["lat_gtruth"])))[1]) + 15,
                                         max(0, int((~dst_t * (float(r["lon_gtruth"]), float(r["lat_gtruth"])))[0]) - 15):int((~dst_t * (float(r["lon_gtruth"]), float(r["lat_gtruth"])))[0]) + 15], 5)) for r in md]
    info = dict(set=name, regime=reg, n=len(md), mosaic=key, takeoff=T0, camz_source=dict(how), shift_m=shift, agl_check_median=float(np.median(agl_chk)),
                alt_orig_median=float(np.median([float(r["alt"]) for r in md])), relief30_median=float(np.median(relief)), mount={k: [round(a, 3) for a in v] for k, v in mount.items()},
                map=json.load(open(SETS + name + "/set.json"))["map"])
    json.dump(info, open(od + "info.json", "w"), indent=1)
    print("%-52s %-12s n %3d | camz %s | takeoff %.0f | agl(nadir, DEM) median %.0f vs set alt median %.0f | 30 m relief (900 m box) median %.0f m | shift %s" % (
        name, reg, len(md), dict(how), T0, info["agl_check_median"], info["alt_orig_median"], info["relief30_median"], shift), flush=True)
with open(OUT + "fidelity.txt", "w") as fh:
    fh.write("band | dev2 target lap / colfpn / vig / grad | degraded HyTES | clean HyTES (medians); rule: degraded within +-25 %% of dev2 (gradient also depends on scene texture: dev2 is low-texture desert)\n")
    for b in sorted(fid):
        a = np.array(fid[b]); d, c = np.median(a[:, :4], 0), np.median(a[:, 4:], 0); t = [T[b][k] for k in ("lap", "col", "vig", "grad")]
        ok = ["ok" if abs(x - y) <= 0.25 * abs(y) else "OFF" for x, y in zip(d, t)]
        fh.write("%s n %d | dev2 %s | degraded %s %s | clean %s\n" % (BANDS[b], len(a), np.round(t, 3).tolist(), np.round(d, 3).tolist(), ok, np.round(c, 3).tolist()))
print(open(OUT + "fidelity.txt").read())
print("BUILD_DONE")
