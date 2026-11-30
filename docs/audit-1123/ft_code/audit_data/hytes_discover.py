"""Step 2 set discovery (24 Nov, read-only): every pipeline HyTES eval set with corrected truth (_s0 / _tc; hif_* without one only if its line has a stage-0
line shift), a held-out site (stage-0 dev or test), a line mosaic (height layer) and not a `halves` render. Prints height, relief / height, map source, class."""
import glob, os, csv, json, gzip, re, collections
import numpy as np, rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
S = "/scratch/yashm.iitp/"; SETS = S + "full_v/eval/sets/"
mos = {}
for p in glob.glob(S + "hif_strips/out/*/mosaics/*.tif") + glob.glob(S + "ideaforge_mosaics1204/mosaics_filled/*.tif") + glob.glob(S + "ideaforge_data_update_post_midterm/strips/out/*/mosaics/*.tif"):
    mos.setdefault(os.path.basename(p)[:-4], p)
split = collections.defaultdict(collections.Counter)
with gzip.open(S + "hif_fine_v1/stage0/frames_split_labels.csv.gz", "rt") as f:
    for r in csv.DictReader(f): split[r["site"]][r["split"]] += 1
segs = {r["source"]: r for r in csv.DictReader(open(S + "hif_fine_v1/stage0/segments_v2.csv"))}
names = sorted(os.listdir(SETS))
out = []
for s in names:
    if not (s.startswith("hif_") or s.startswith("mt_")) or "Water" in s: continue
    base = re.sub(r"_(s0|tc)$", "", s)
    has_fix = s.endswith(("_s0", "_tc"))
    if not has_fix and (base + "_s0" in names or base + "_tc" in names): continue      # the corrected copy is listed instead
    sj = json.load(open(SETS + s + "/set.json"))
    if "halves" in str(sj.get("source", "")) or "halves" in str(sj): continue
    md = list(csv.DictReader(open(SETS + s + "/metadata.csv")))
    fn = md[0]["filename"]
    m = re.search(r"([A-Za-z]+(?:Box\d+)?(?:ZA|IT|GB|SE|FI|CA|AZ|TX|NG)?)(?:_|$|\.)", re.sub(r"^\d{4}_\d\d_\d\d_\d{6}_|^\d{8}t\d{6}_|^old_", "", fn))
    site = None
    for k in split:
        if k in fn or k in s: site = k; break
    if site is None or split[site].get("train"): continue        # held-out only (stage-0 dev / test)
    key = next((k for k in sorted(mos, key=len, reverse=True) if fn.startswith(k) or k in fn), None)
    if key is None:
        stem = re.sub(r"_r\d+_\d+\.png$|_\d{3,4}\.png$", "", fn); key = next((k for k in mos if stem in k or k in stem), None)
    if key is None: out.append((s, site, "no mosaic")); continue
    line_shift = segs.get(key, {}).get("seg_ok")
    if not has_fix and line_shift != "True": out.append((s, site, "no corrected truth")); continue
    d = rasterio.open(mos[key]); tr = Transformer.from_crs("EPSG:4326", d.crs, always_xy=True); bi = list(d.descriptions).index("height") + 1
    rr, hs = [], []
    for r in md[::max(1, len(md) // 30)]:
        x, y = tr.transform(float(r["lon_gtruth"]), float(r["lat_gtruth"])); h = float(r["alt"]); side = 320 * h / float(r["cam_fx"])
        a = d.read(bi, window=from_bounds(x - side / 2, y - side / 2, x + side / 2, y + side / 2, d.transform), boundless=True, fill_value=np.nan).astype(float); a = a[np.isfinite(a)]
        if a.size >= 20: rr.append((np.percentile(a, 95) - np.percentile(a, 5)) / h); hs.append(h)
    if not rr: out.append((s, site, "no coverage")); continue
    cfg = json.load(open(S + "full_v/eval/maps/%s/config.json" % sj["map"])) if os.path.exists(S + "full_v/eval/maps/%s/config.json" % sj["map"]) else {}
    try:
        mp = rasterio.open(cfg["map"]); msrc = "%.1fm %db" % (mp.res[0], mp.count)
    except Exception: msrc = "?"
    hm = float(np.median(hs)); reg = "2-3km" if hm >= 2000 else "1-2km" if hm >= 1000 else "<1km"
    out.append((s, site, "%s %s | n %4d h %5.0f relief/h %.3f %-5s | map %s | mosaic %s | truth %s" % (reg, split[site].most_common(1)[0][0], len(md), hm, float(np.median(rr)),
               "HILLY" if np.median(rr) >= 0.05 else "flat", msrc, key[:45], "fix" if has_fix else "line shift")))
for o in out: print("%-58s %-22s %s" % o)
