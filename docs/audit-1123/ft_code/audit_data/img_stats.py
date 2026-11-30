"""Dataset audit 23 Nov, part 1b: image statistics of every dataset against the real final camera (dev2) and d1, per height band.
Each frame is read as stored (raw counts), then brought to the final camera's format: 320 x 256 (INTER_AREA when larger), 1-99 % stretch to [0, 1]
(the engine's own stretch). Measured per frame:
  dyn_bits   log2(p99 - p1) of the RAW counts (how many grey levels the scene really uses; 8-bit stored x257 data shows as <= 8)
  levels     number of distinct raw values in the frame
  grad       mean gradient magnitude of the stretched frame (sharpness / edge density)
  hf         share of spectral power above 0.25 cycles / px (fine detail), stretched frame, Hann window
  slope      log-log slope of the radial power spectrum between 0.02 and 0.25 cycles / px
  noise      robust sigma of (frame - 3x3 median) in stretched units (temporal + fixed-pattern noise floor)
  col_fpn    std of the column means of that residual / its overall std (vertical striping); row_fpn the same for rows
  vig        mean of the 15 % corners / mean of the central 30 % of the stretched frame (< 1 = darker corners). Averaged over many frames, scene content
             cancels and the lens / sensor vignetting remains.
Output: audit_data_1123/img_stats.csv (one row per frame) and a printed table (median per dataset x band)."""
import csv, glob, json, os, re, sys, random, collections
import numpy as np, cv2
from multiprocessing import Pool

S = "/scratch/yashm.iitp/"; OUT = S + "hif_fine_v1/audit_data_1123/"; SETS = S + "full_v/eval/sets/"
N_PER = int(os.environ.get("N_PER", 40))
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 2000), (2000, 2500), (2500, 3300)]


def band(h):
    for a, b in BANDS:
        if a <= h < b:
            return "%d-%d" % (a, b)
    return "other"


def stats(path):
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if raw.ndim == 3:
        raw = raw[..., 0]
    r = raw.astype(np.float64)
    lo, hi = np.percentile(r, (1, 99)); levels = len(np.unique(raw))
    f = r
    if f.shape[1] > 320:
        f = cv2.resize(f, (320, int(round(f.shape[0] * 320 / f.shape[1]))), interpolation=cv2.INTER_AREA)
    f = np.clip((f - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)
    h, w = f.shape
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    grad = float(np.mean(np.hypot(gx, gy)))
    win = np.outer(np.hanning(h), np.hanning(w)); F = np.abs(np.fft.fftshift(np.fft.fft2((f - f.mean()) * win))) ** 2
    yy, xx = np.mgrid[0:h, 0:w]; rr = np.hypot((yy - h / 2) / h, (xx - w / 2) / w)
    tot = F[rr > 0.005].sum(); hf = float(F[rr > 0.25].sum() / max(tot, 1e-12))
    bins = np.linspace(0.02, 0.25, 12); pw = [F[(rr >= bins[i]) & (rr < bins[i + 1])].mean() for i in range(len(bins) - 1)]
    cen = (bins[:-1] + bins[1:]) / 2
    slope = float(np.polyfit(np.log(cen), np.log(np.maximum(pw, 1e-20)), 1)[0])
    res = f - cv2.medianBlur(f, 3)
    noise = float(1.4826 * np.median(np.abs(res - np.median(res))))
    sd = res.std() + 1e-9
    col = float(res.mean(0).std() / sd); row = float(res.mean(1).std() / sd)
    ch, cw = int(h * 0.15), int(w * 0.15)
    corners = np.concatenate([f[:ch, :cw].ravel(), f[:ch, -cw:].ravel(), f[-ch:, :cw].ravel(), f[-ch:, -cw:].ravel()])
    c0y, c0x = int(h * 0.35), int(w * 0.35)
    centre = f[c0y:h - c0y, c0x:w - c0x]
    vig = float(corners.mean() / max(centre.mean(), 1e-6))
    return dict(dyn_bits=float(np.log2(max(hi - lo, 1))), levels=levels, dtype=str(raw.dtype), shape="%dx%d" % raw.shape[::-1], grad=grad, hf=hf, slope=slope,
                noise=noise, col_fpn=col, row_fpn=row, vig=vig)


def job(a):
    ds, grp, h, dn, path = a
    try:
        s = stats(path)
    except Exception as e:  # noqa: BLE001
        return dict(ds=ds, grp=grp, h=h, band=band(h), dn=dn, path=path, err=repr(e)[:100])
    if s is None:
        return dict(ds=ds, grp=grp, h=h, band=band(h), dn=dn, path=path, err="unreadable")
    return dict(ds=ds, grp=grp, h=h, band=band(h), dn=dn, path=path, **s)


def sample(items, key=lambda x: x[2], n=N_PER, seed=0):
    rng = random.Random(seed); by = collections.defaultdict(list)
    for it in items:
        by[band(key(it))].append(it)
    out = []
    for b, L in by.items():
        rng.shuffle(L); out += L[:n]
    return out


def fl(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return d


jobs = []
# real final camera and d1 (organisers)
for r in csv.DictReader(open(S + "audit_1121/dev2/sets/metadata.csv")):
    jobs.append(("dev2 (real final camera)", "", fl(r["alt"]), "?", S + "audit_1121/dev2/sets/images/" + r["filename"]))
jobs = sample(jobs, n=80)
J = list(jobs)
for name, s, grpf in (("d1raw (organisers)", "d1raw", None), ("P4_val300 (synthetic from NAIP)", "P4_val300", None)):
    L = [(name, "", fl(r["alt"]), "?", SETS + s + "/images/" + r["filename"]) for r in csv.DictReader(open(SETS + s + "/metadata.csv"))]
    J += sample(L, n=60 if s == "d1raw" else 30)
# HyTES pipeline sets of the own dev
L = []
for s in ["20140703t172752_CanyonLands_tc", "20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater_tc", "20190501t210017_YoloCA_tc", "20231109t121336_AgulhasBox5ZA_tc",
          "hif_SwartbergBox7ZA_tc", "mt_train_old_20140703172752_s0", "mt_train_old_20230622114838_s0", "mt_train_old_20231109121336_s0", "mt_train_20210824t104744_KirunaSE_s0"]:
    L += [("own-dev HyTES sets", s, fl(r["alt"]), "day", SETS + s + "/images/" + r["filename"]) for r in csv.DictReader(open(SETS + s + "/metadata.csv"))]
J += sample(L, n=40)
# tuav_val (pipeline copy at native resolution)
L = [("tuav_val (real DJI, native 1280)", "", fl(r["alt"]), "day" if "_day_" in r["filename"] else "night", SETS + "tuav_val/images/" + r["filename"]) for r in csv.DictReader(open(SETS + "tuav_val/metadata.csv"))]
J += sample(L, n=60)
# training pools: HyTES 128k by origin, hif_best, Merged-Split boson / thermal_uav copies
man = list(csv.DictReader(open(S + "ideaforge_hytes_finetune/manifest.csv")))
for org in ("hif_final", "hytes2boson_out", "new"):
    L = [("HyTES 128k origin=" + org, r["sat_source"], fl(r["agl_m"]), "day", S + "ideaforge_hytes_finetune/" + r["frame"]) for r in man if r["origin"] == org]
    J += sample(L, n=30, seed=1)
L = []
for m in glob.glob(S + "hif_best/*/*/meta.csv"):
    d = os.path.dirname(m)
    L += [("hif_best", m.split("/")[-3], fl(r.get("agl_m") or r["alt"]), "day", d + "/frames/" + r["filename"]) for r in csv.DictReader(open(m))]
J += sample(L, n=30, seed=2)
ms = [r for r in csv.DictReader(open(S + "Merged-Split/metadata.csv")) if r["source"] in ("boson_real", "thermal_uav")]
for src in ("boson_real", "thermal_uav"):
    L = [("Merged-Split " + src + " (320x256 copy)", r["split"], fl(r["alt"]), "?", S + "Merged-Split/" + r["image"]) for r in ms if r["source"] == src]
    J += sample(L, n=60, seed=3)
print("frames to measure", len(J), flush=True)
with Pool(int(os.environ.get("PROCS", 46))) as p:
    R = p.map(job, J, chunksize=4)
keys = sorted({k for r in R for k in r})
with open(OUT + "img_stats.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(R)
ok = [r for r in R if "err" not in r]
print("measured", len(ok), "errors", len(R) - len(ok), collections.Counter(r["err"][:40] for r in R if "err" in r).most_common(4))
M = ("dyn_bits", "levels", "grad", "hf", "slope", "noise", "col_fpn", "row_fpn", "vig")
print("%-40s %-10s %4s " % ("dataset", "band", "n") + " ".join("%8s" % m for m in M) + "  dtype/shape")
for ds in sorted({r["ds"] for r in ok}):
    for b in [("%d-%d" % x) for x in BANDS] + ["ALL"]:
        sel = [r for r in ok if r["ds"] == ds and (b == "ALL" or r["band"] == b)]
        if not sel:
            continue
        print("%-40s %-10s %4d " % (ds[:40], b, len(sel)) + " ".join("%8.3f" % np.median([r[m] for r in sel]) for m in M) + "  %s" % collections.Counter(r["dtype"] + " " + r["shape"] for r in sel).most_common(1)[0][0])
