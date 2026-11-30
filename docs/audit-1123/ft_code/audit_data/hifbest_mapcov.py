"""hif_best map coverage (24 Nov, read-only): which hif_best frames have an EXISTING satellite map on PARAM covering their footprint, by geometry
(not by line id). Rule: a frame counts as pairable if one map contains the square centre +- R (R = 1.5 x half-diagonal of the nadir footprint
+ agl*tan(tilt)) and >= 95 % of that square is valid (non-nodata, non-zero) in a decimated read."""
import csv, glob, json, math, os, re, collections
import numpy as np, rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from pyproj import Transformer
S = "/scratch/yashm.iitp/"; HB = S + "hif_best/"; C = collections.Counter
SRC = {"128k sat": S + "ideaforge_hytes_finetune/sat/*.tif", "128k test sat": S + "ideaforge_hytes_finetune_test/sat/*.tif",
       "128k val sat": S + "ideaforge_hytes_finetune_val/sat/*.tif", "post-midterm sat": S + "ideaforge_data_update_post_midterm/sat/*.tif",
       "post-midterm sat_small": S + "ideaforge_data_update_post_midterm/sat_small/*.tif", "post-midterm naip_holes": S + "ideaforge_data_update_post_midterm/sat_naip_holes/*.tif",
       "model_train maps_pan": S + "model_train/maps_pan/*.tif", "coarse_conf maps": S + "ideaforge_coarse_conf/data/maps/*.tif",
       "fine_retrieval refs": S + "fine_retrieval_fine_tuning/refs/*/reference_map/*/*.tif"}
maps = []
for k, g in SRC.items():
    for p in sorted(glob.glob(g)):
        try:
            with rasterio.open(p) as d:
                if d.crs is None: continue
                maps.append(dict(src=k, path=p, crs=d.crs, b=d.bounds, ll=transform_bounds(d.crs, "EPSG:4326", *d.bounds), res=abs(d.res[0]) * (111320 if d.crs.is_geographic else 1), nb=d.count))
        except Exception as e: print("unreadable", p, e)
for p in glob.glob(S + "full_v/eval/maps/*/config.json"):
    m = json.load(open(p)).get("map")
    if m and os.path.exists(m) and m not in {x["path"] for x in maps}:
        with rasterio.open(m) as d: maps.append(dict(src="eval maps", path=m, crs=d.crs, b=d.bounds, ll=transform_bounds(d.crs, "EPSG:4326", *d.bounds), res=abs(d.res[0]) * (111320 if d.crs.is_geographic else 1), nb=d.count))
print(flush=True); print("satellite maps found:", dict(C(m["src"] for m in maps)), "| total", len(maps))
rows = []
for mf in glob.glob(HB + "*/*/meta.csv"):
    if "/_" in mf.replace(HB, "/"): continue
    for r in csv.DictReader(open(mf)): r["_line"] = mf.split("/")[-2]; r["_terr"] = mf.split("/")[-3]; rows.append(r)
print("hif_best frames", len(rows), "lines", len({r["_line"] for r in rows}))
sp = collections.defaultdict(C)
import gzip
with gzip.open(S + "hif_fine_v1/stage0/frames_split_labels.csv.gz", "rt") as fh:
    for r in csv.DictReader(fh): sp[r["site"]][r["split"]] += 1
site_of = lambda lid: re.sub(r"_Line.*|_[0-9a-f]{4}_h\d+$|_\d{8}$", "", re.sub(r"^\d{4}_\d\d_\d\d_\d{6}_|^\d{8}t\d{6}_", "", lid)).split("_")[0]
tr = {}; res = []; cache = {}
for r in rows:
    lat, lon = float(r["lat_gtruth"]), float(r["lon_gtruth"]); agl = float(r["agl_m"]); fx = float(r["cam_fx"])
    tilt = math.radians(min(math.hypot(((float(r["pitch"]) + 180) % 360 - 180), ((float(r["roll"]) + 180) % 360 - 180)), 30))
    R = 1.5 * agl * math.hypot(160, 128) / fx + agl * math.tan(tilt)
    dlat = R / 111320.0; dlon = R / (111320.0 * math.cos(math.radians(lat)))
    best = None
    if len(res) % 500 == 0: print("progress", len(res), "of", len(rows), flush=True)
    for m in sorted(maps, key=lambda m: m["res"]):
        a = m["ll"]
        if not (a[0] <= lon - dlon and a[2] >= lon + dlon and a[1] <= lat - dlat and a[3] >= lat + dlat): continue
        key = str(m["crs"])
        if key not in tr: tr[key] = Transformer.from_crs("EPSG:4326", m["crs"], always_xy=True)
        x, y = tr[key].transform(lon, lat)
        Rm = R if not m["crs"].is_geographic else None
        bb = (x - R, y - R, x + R, y + R) if Rm else (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
        b = m["b"]
        if not (b.left <= bb[0] and b.right >= bb[2] and b.bottom <= bb[1] and b.top >= bb[3]): continue
        if m["path"] not in cache: cache[m["path"]] = rasterio.open(m["path"])
        d = cache[m["path"]]
        a_ = d.read(1, window=from_bounds(*bb, d.transform), out_shape=(48, 48))
        nd = d.nodata
        v = float(np.mean((a_ != 0) & (a_ != nd if nd is not None else True)))
        if v >= 0.95: best = dict(m, v=v); break
    res.append((r, best))
ok = [(r, m) for r, m in res if m]
s = lambda r: site_of(r["_line"])
spl = lambda r: (sp[s(r)].most_common(1)[0][0] if sp.get(s(r)) else "new site")
band = lambda a: "<500" if a < 500 else "500-1000" if a < 1000 else "1000-1500" if a < 1500 else "1500-2000" if a < 2000 else "2000-2500" if a < 2500 else "2500-3000"
print("\nPAIRABLE frames (existing map covers footprint, >=95 %% valid): %d of %d | lines %d of %d | sites %d of %d" % (
    len(ok), len(res), len({r["_line"] for r, _ in ok}), len({r["_line"] for r, _ in res}), len({s(r) for r, _ in ok}), len({s(r) for r, _ in res})))
print("pairable by stage-0 split of site:", dict(C(spl(r) for r, _ in ok)), "| all frames:", dict(C(spl(r) for r, _ in res)))
print("pairable by height band:", dict(sorted(C(band(float(r["agl_m"])) for r, _ in ok).items())), "| all:", dict(sorted(C(band(float(r["agl_m"])) for r, _ in res).items())))
print("pairable by terrain folder:", dict(C(r["_terr"] for r, _ in ok)))
print("pairable by tier:", dict(C(r.get("tier", "") for r, _ in ok)), "| all:", dict(C(r.get("tier", "") for r, _ in res)))
print("best map source:", dict(C(m["src"] for _, m in ok)), "| map resolution m:", dict(sorted(C(round(m["res"], 2) for _, m in ok).items())))
print("pairable sites:", dict(C(s(r) for r, _ in ok).most_common()))
print("new (non-stage-0) sites pairable:", sorted({s(r) for r, _ in ok if spl(r) == "new site"}))
mt = HB + "Mountain/frames"
mn = set(os.listdir(mt)) if os.path.isdir(mt) else set()
print("Mountain-subset frames pairable: %d of %d" % (sum(r["filename"] in mn for r, _ in ok), len(mn)))
part = [(r, m) for r, m in res if not m and any(a["ll"][0] <= float(r["lon_gtruth"]) <= a["ll"][2] and a["ll"][1] <= float(r["lat_gtruth"]) <= a["ll"][3] for a in maps)]
print("centre inside some map but footprint not fully covered / not valid: %d frames" % len(part))
with open(S + "hif_fine_v1/audit_data_1123/hifbest_pairable.csv", "w") as fh:
    w = csv.writer(fh); w.writerow(["terr", "line", "filename", "site", "split", "agl_m", "map", "map_src", "map_res_m", "valid"])
    for r, m in ok: w.writerow([r["_terr"], r["_line"], r["filename"], s(r), spl(r), r["agl_m"], m["path"], m["src"], round(m["res"], 2), round(m["v"], 3)])
