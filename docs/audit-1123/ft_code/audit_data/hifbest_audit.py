"""hif_best audit (24 Nov, read-only). What hif_best is, how it was made and how it differs from the older HyTES pools.
Reads: hif_best/*/*/meta.csv (rendered lines), _cfg/*_cfg.json (render configs incl. offsets), qc/*.json, _hm_* (frames picked from hif_merged),
_mountain/frame_relief.csv, the 128k manifest, stage-0 labels / splits / segments, mosaic paths; samples images and gt files."""
import csv, glob, gzip, json, math, os, re, collections
import numpy as np, cv2
S = "/scratch/yashm.iitp/"; HB = S + "hif_best/"
C = collections.Counter
lines = sorted(d for d in glob.glob(HB + "*/*/") if os.path.basename(d.rstrip("/")) not in ("images", "frames") and not os.path.basename(os.path.dirname(d.rstrip("/"))).startswith("_"))
rows = []; empty = 0; terr = C(); cfgs = {}
for d in lines:
    lid = os.path.basename(d.rstrip("/")); t = d.rstrip("/").split("/")[-2]
    mf = d + "meta.csv"
    if not os.path.exists(mf) or os.path.getsize(mf) < 10: empty += 1; continue
    rr = list(csv.DictReader(open(mf)))
    if not rr: empty += 1; continue
    for r in rr: r["_line"] = lid; r["_terr"] = t; r["_dir"] = d
    rows += rr; terr[t] += len(rr)
    cf = HB + "_cfg/%s_cfg.json" % lid
    if os.path.exists(cf): cfgs[lid] = json.load(open(cf))
print("line folders %d (empty / no meta %d) | rendered frames %d | by folder %s" % (len(lines), empty, len(rows), dict(terr)))
print("meta columns:", list(rows[0])[:60])
# render settings
ss = C(json.dumps({k: c.get(k) for k in ("ss", "min_valid", "coarse_valid", "seed", "n_frames")}) for c in cfgs.values())
print("render configs %d; settings %s" % (len(cfgs), ss.most_common(3)))
offs = [(c["lines"][0].get("offset_e_m", 0), c["lines"][0].get("offset_n_m", 0)) for c in cfgs.values() if c.get("lines")]
nz = [o for o in offs if abs(o[0]) + abs(o[1]) > 0]
print("line offsets applied in render config: %d of %d non-zero; |offset| median %.1f m, p90 %.1f m" % (len(nz), len(offs), np.median([math.hypot(*o) for o in nz]) if nz else 0, np.percentile([math.hypot(*o) for o in nz], 90) if nz else 0))
src = C(os.path.dirname(c["lines"][0]["mosaic"]).replace(S, "") for c in cfgs.values() if c.get("lines"))
print("mosaic sources:", dict(src))
# heights, frames per line, pose
f = lambda k: np.array([float(r[k]) for r in rows if r.get(k) not in ("", None)])
agl = f("agl_m") if "agl_m" in rows[0] else f("alt")
print("agl_m: p0/10/50/90/100 %s" % np.percentile(agl, [0, 10, 50, 90, 100]).round(0).tolist())
bands = C(("%d-%d" % (b, b + 500)) if b >= 500 else ("<300" if a < 300 else "300-500") for a in agl for b in [int(a // 500 * 500)])
print("height bands:", dict(sorted(bands.items())))
fpl = C(r["_line"] for r in rows); v = np.array(list(fpl.values()))
print("frames per line: median %d, p10 %d, p90 %d, max %d" % (np.median(v), np.percentile(v, 10), np.percentile(v, 90), v.max()))
for k in ("pitch", "roll"):
    a = f(k); a = (a + 180) % 360 - 180; print("%s |deg| p50 %.1f p90 %.1f max %.1f" % (k, np.median(np.abs(a)), np.percentile(np.abs(a), 90), np.abs(a).max()))
tags = {k: dict(C(r.get(k, "") for r in rows).most_common(6)) for k in ("rule_tag", "downsampled", "tier", "registration", "height_bin_m") if k in rows[0]}
print("render tags:", tags)
# day / night from utc time + longitude
dn = C()
for r in rows:
    h = r.get("local_solar_hour")
    try:
        h = float(h); dn["day" if 7 <= h <= 17 else "night" if (h < 5 or h > 20) else "twilight"] += 1
    except Exception:
        dn["unknown"] += 1
print("day / night (local solar hour):", dict(dn))
# sites and stage-0 splits
site_of = lambda lid: re.sub(r"_Line.*|^\d{4}_\d\d_\d\d_\d{6}_|^\d{8}t\d{6}_|_[0-9a-f]{4}_h\d+$|_\d{8}$", "", re.sub(r"^\d{4}_\d\d_\d\d_\d{6}_", "", lid)).split("_")[0]
sp = collections.defaultdict(C)
with gzip.open(S + "hif_fine_v1/stage0/frames_split_labels.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh): sp[r["site"]][r["split"]] += 1
sites = C(); s0 = C()
for r in rows:
    s = r.get("site") or site_of(r["_line"]); sites[s] += 1
    s0[sp[s].most_common(1)[0][0] if sp.get(s) else "site not in stage-0 (new)"] += 1
print("sites %d; frames by stage-0 split of their site: %s" % (len(sites), dict(s0)))
new_sites = sorted({s for s in sites if not sp.get(s)})
print("sites not in stage-0 (%d): %s" % (len(new_sites), new_sites[:40]))
# overlap with the 128k: same lines? same frames?
M = list(csv.DictReader(open(S + "ideaforge_hytes_finetune/manifest.csv")))
mlines = {r["line_id"] for r in M}; mfiles = {r["filename"] for r in M}
lin = {r["_line"] for r in rows}
print("rendered lines also in the 128k (same line id): %d of %d | identical frame file names: %d" % (len(lin & mlines), len(lin), sum(r["filename"] in mfiles for r in rows)))
# a map exists? (sat crop in the 128k for the line)
sat = {r["line_id"]: r["sat_map"] for r in M}
print("lines with a 128k satellite map: %d of %d" % (len(lin & set(sat)), len(lin)))
# hm_ part (frames copied from hif_merged)
hm = list(csv.DictReader(open(HB + "_hm_meta.csv")))
print("\n_hm part: %d frames picked from hif_merged (%d lines), by band %s" % (len(hm), len({list(r.values())[-1] for r in hm}), dict(sorted(C(r["band"] for r in hm).items()))))
# relief
fr = HB + "_mountain/frame_relief.csv"
if os.path.exists(fr):
    R = list(csv.DictReader(open(fr))); k = [c for c in R[0] if "relief" in c]
    print("relief table %d rows, columns %s" % (len(R), list(R[0])[:12]))
    for c in k:
        a = np.array([float(x[c]) for x in R if x[c] not in ("", "nan")]); print("   %s: p50 %.0f p90 %.0f m, >100 m %.0f %%" % (c, np.median(a), np.percentile(a, 90), 100 * (a > 100).mean()))
mt = HB + "_mountain/mtn_list.csv"
if os.path.exists(mt): print("mountain list rows:", sum(1 for _ in open(mt)) - 1)
print("Mountain folder:", os.listdir(HB + "Mountain")[:5], "frames", len(glob.glob(HB + "Mountain/*/*.png")) + len(glob.glob(HB + "Mountain/frames/*.png")))
# images
rng = np.random.default_rng(0); smp = [rows[i] for i in rng.choice(len(rows), min(200, len(rows)), replace=False)]
dt = C(); lv = []; vf = []
for r in smp:
    a = cv2.imread(r["_dir"] + "frames/" + r["filename"], cv2.IMREAD_UNCHANGED)
    if a is None: dt["unreadable"] += 1; continue
    dt["%s %dx%d" % (a.dtype, a.shape[1], a.shape[0])] += 1; lv.append(len(np.unique(a)))
print("\nimages (200 sampled): %s | grey levels median %d" % (dict(dt), np.median(lv)))
qc = C()
for d in rng.choice(sorted({r["_dir"] for r in rows}), 40, replace=False):
    for q in glob.glob(d + "qc/frames.json"):
        for fr_ in json.load(open(q)):
            for g in fr_["gates"]: qc[(g["name"], g["passed"])] += 1
print("QC gates on 40 lines:", dict(qc))
