"""Dataset audit 23 Nov, part 1c: terrain relief under each frame, from a DEM that exists on PARAM (nothing fetched):
  d1 / dev2: Copernicus GLO-30 tiles (audit_1121/dem, audit_1121/dev2/dem); boson: Merged-Split raw dem.tif; HyTES (128k pool, stage-0 splits, hif_best,
  own-dev HyTES sets): the 'height' layer of the line's own HyTES mosaic (ideaforge_mosaics1204/mosaics_filled, 823 lines; the HyTES product's DEM).
Per frame: footprint = square of side 320 * alt / fx centred on the truth position; relief = p95 - p5 of ground height inside; ratio = relief / alt
(the size of the parallax term: > 0.05 means a single plane misplaces footprint edges by > 5 % of the height). Thermal-UAV and P4: no DEM on PARAM -> not measured.
Output: audit_data_1123/relief.csv + table (median, p90 per dataset x band, share of frames with ratio > 0.05 and relief > 100 m)."""
import csv, glob, gzip, os, random, collections, math
import numpy as np, rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
from multiprocessing import Pool

S = "/scratch/yashm.iitp/"; OUT = S + "hif_fine_v1/audit_data_1123/"; SETS = S + "full_v/eval/sets/"
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 2000), (2000, 2500), (2500, 3300)]


def band(h):
    for a, b in BANDS:
        if a <= h < b:
            return "%d-%d" % (a, b)
    return "other"


_DS = {}


def ds(p):
    if p not in _DS:
        _DS[p] = rasterio.open(p)
    return _DS[p]


def relief_at(paths, lat, lon, side_m, band_idx=1):
    for p in paths:
        d = ds(p)
        tr = Transformer.from_crs("EPSG:4326", d.crs, always_xy=True)
        x, y = tr.transform(lon, lat)
        if d.crs.is_geographic:
            hx = side_m / 2 / (111320 * math.cos(math.radians(lat))); hy = side_m / 2 / 110540
        else:
            hx = hy = side_m / 2
        b = d.bounds
        if not (b.left <= x <= b.right and b.bottom <= y <= b.top):
            continue
        w = from_bounds(x - hx, y - hy, x + hx, y + hy, d.transform)
        a = d.read(band_idx, window=w, boundless=True, fill_value=np.nan).astype(float)
        if d.nodata is not None:
            a[a == d.nodata] = np.nan
        a = a[np.isfinite(a) & (a > -500)]
        if a.size < 9:
            continue
        p5, p95 = np.percentile(a, (5, 95))
        return float(p95 - p5), float(a.mean())
    return None


def job(t):
    dsname, alt, fx, lat, lon, paths, bi = t
    side = 320.0 * alt / fx
    try:
        r = relief_at(paths, lat, lon, side, bi)
    except Exception as e:  # noqa: BLE001
        return dict(ds=dsname, alt=alt, band=band(alt), err=repr(e)[:80])
    if r is None:
        return dict(ds=dsname, alt=alt, band=band(alt), err="no dem cover")
    return dict(ds=dsname, alt=alt, band=band(alt), relief=r[0], ratio=r[0] / max(alt, 1.0), elev=r[1])


def fl(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return d


rnd = random.Random(0)
J = []
G30_D1 = sorted(glob.glob(S + "audit_1121/dem/*.tif")); G30_D2 = sorted(glob.glob(S + "audit_1121/dev2/dem/*.tif"))
for r in csv.DictReader(open(SETS + "d1raw/metadata.csv")):
    J.append(("d1", fl(r["alt"]), fl(r["cam_fx"]), fl(r["lat_gtruth"]), fl(r["lon_gtruth"]), G30_D1, 1))
for r in csv.DictReader(open(S + "audit_1121/dev2/sets/metadata.csv")):
    J.append(("dev2", fl(r["alt"]), fl(r["cam_fx"]), fl(r["lat_gtruth"]), fl(r["lon_gtruth"]), G30_D2, 1))
BOS = [S + "Merged-Split/raw/boson_real/maps/boson/dem.tif"]
bos = [r for r in csv.DictReader(open(S + "Merged-Split/metadata.csv")) if r["source"] == "boson_real"]
for r in rnd.sample(bos, 400):
    J.append(("boson_real", fl(r["alt"]), fl(r["cam_fx"]), fl(r["lat_gtruth"]), fl(r["lon_gtruth"]), BOS, 1))
# HyTES: the line's own mosaic (band 4 = height)
MOS = S + "ideaforge_mosaics1204/mosaics_filled/"
mos = {os.path.basename(p)[:-4]: p for p in glob.glob(MOS + "*.tif")}
man = list(csv.DictReader(open(S + "ideaforge_hytes_finetune/manifest.csv")))
spl = {}
with gzip.open(S + "hif_fine_v1/stage0/labels_v2.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        spl[r["filename"]] = (r["split"], r["label_status"])
by = collections.defaultdict(list)
for r in man:
    sp, st = spl.get(r["filename"], ("?", "?"))
    key = "HyTES stage0 verified " + sp if st == "verified" else "HyTES 128k other"
    by[(key, band(fl(r["agl_m"])))].append(r)
miss = 0
for (key, b), L in by.items():
    for r in rnd.sample(L, min(60, len(L))):
        p = mos.get(r["source"])
        if p is None:
            miss += 1; continue
        J.append((key, fl(r["agl_m"]), fl(r["cam_fx"]), fl(r["lat_gtruth"]), fl(r["lon_gtruth"]), [p], 4))
for m in glob.glob(S + "hif_best/*/*/meta.csv"):
    lid = m.split("/")[-2]; p = mos.get(lid)
    if p is None:
        continue
    rows = list(csv.DictReader(open(m)))
    for r in rnd.sample(rows, min(3, len(rows))):
        J.append(("hif_best", fl(r.get("agl_m") or r["alt"]), fl(r["cam_fx"]), fl(r["lat_gtruth"]), fl(r["lon_gtruth"]), [p], 4))
print("HyTES rows without a mosaic:", miss, "| frames to measure", len(J), flush=True)
with Pool(int(os.environ.get("PROCS", 46))) as pool:
    R = pool.map(job, J, chunksize=4)
keys = sorted({k for r in R for k in r})
with open(OUT + "relief.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(R)
print("errors:", collections.Counter(r["err"] for r in R if "err" in r).most_common(5))
print("%-34s %-10s %5s %9s %9s %9s %8s %8s" % ("dataset", "band", "n", "relief50", "relief90", "ratio50", ">5%", ">100m"))
for d in sorted({r["ds"] for r in R}):
    for b in [("%d-%d" % x) for x in BANDS] + ["ALL"]:
        sel = [r for r in R if r["ds"] == d and "err" not in r and (b == "ALL" or r["band"] == b)]
        if not sel:
            continue
        rl = np.array([r["relief"] for r in sel]); ra = np.array([r["ratio"] for r in sel])
        print("%-34s %-10s %5d %9.0f %9.0f %9.3f %8.2f %8.2f" % (d, b, len(sel), np.median(rl), np.percentile(rl, 90), np.median(ra), (ra > 0.05).mean(), (rl > 100).mean()))
