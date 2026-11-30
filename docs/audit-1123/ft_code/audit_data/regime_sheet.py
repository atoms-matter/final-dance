"""Sheets of failing frames (unanswered / wrong / 0 points) at L0 on degraded frames, for the sets named on the command line: degraded query, query
turned north-up (yaw + 180), map at the truth (footprint x 1.4, the engine's own reference map). Also each frame's wc (land-cover) mix where known."""
import csv, json, math, sys, os
import numpy as np, cv2, rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
RG = "/scratch/yashm.iitp/hif_fine_v1/regime_1124/"; RR = "/scratch/yashm.iitp/audit_1121/runs_regime/"; OUT = "/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/"
MAN = {r["filename"]: r for r in csv.DictReader(open("/scratch/yashm.iitp/ideaforge_hytes_finetune/manifest.csv"))}
T = 200
def st(a):
    a = a.astype(np.float32); v = a[a > 0] if (a > 0).any() else a; lo, hi = np.percentile(v, (1, 99)); return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
def fit(img):
    h, w = img.shape[:2]; s = T / max(h, w); im = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s)))); o = np.zeros((T, T), np.uint8); o[(T - im.shape[0]) // 2:(T - im.shape[0]) // 2 + im.shape[0], (T - im.shape[1]) // 2:(T - im.shape[1]) // 2 + im.shape[1]] = im; return o
for s in sys.argv[1:]:
    info = json.load(open(RG + s + "/info.json")); meta = {r["filename"]: r for r in csv.DictReader(open(RG + s + "/metadata_L0.csv"))}
    cfg = json.load(open("/scratch/yashm.iitp/full_v/eval/maps/%s/config.json" % info["map"])); d = rasterio.open(cfg["map"]); tr = Transformer.from_crs("EPSG:4326", d.crs, always_xy=True)
    rows = [json.loads(l) for l in open(RR + "rg_%s_g20_tiltsel_L0/rows.jsonl" % s[:40])]
    bad = [x for x in rows if x["status"] != "skipped_map" and (x["status"] != "match" or (x.get("points") or 0) <= 0)][:10]
    good = [x for x in rows if x.get("points") == 10][:2]
    lines = []; tiles = []
    for x in bad + good:
        m = meta[x["filename"]]; q = st(cv2.imread(RG + s + "/images_deg/" + x["filename"], cv2.IMREAD_UNCHANGED))
        hh, ww = q.shape; M = cv2.getRotationMatrix2D((ww / 2, hh / 2), (float(m["yaw"]) + 180.0), 1.0)
        cs, sn = abs(M[0, 0]), abs(M[0, 1]); nw, nh = int(hh * sn + ww * cs), int(hh * cs + ww * sn); M[0, 2] += nw / 2 - ww / 2; M[1, 2] += nh / 2 - hh / 2
        qn = cv2.warpAffine(q, M, (nw, nh))
        X, Y = tr.transform(float(m["lon_gtruth"]), float(m["lat_gtruth"])); side = 320 * float(m["alt_true"]) / float(m["cam_fx"]) * 1.4
        mp = d.read(1, window=from_bounds(X - side / 2, Y - side / 2, X + side / 2, Y + side / 2, d.transform), boundless=True, fill_value=0, out_shape=(T, T))
        row = np.hstack([fit(q), fit(qn), fit(st(mp))]); lab = "%s %s pts %s alt %.0f" % (x["filename"][-12:-4], x["status"][:6], x.get("points"), float(m["alt_true"]))
        cv2.putText(row, lab, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 255, 1); tiles.append(row)
        mm = MAN.get(x["filename"], {})
        lines.append("%s %s pts %s | why %s | wc water %s tree %s crop %s bare %s | scene_std_K %s | sat %s" % (x["filename"][-16:], x["status"], x.get("points"), x.get("why"),
                     mm.get("wc_water"), mm.get("wc_tree"), mm.get("wc_crop"), mm.get("wc_bare"), mm.get("scene_std_K"), mm.get("sat_source")))
    cv2.imwrite(OUT + "regime_fail_%s.jpg" % s[:40], np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("== %s (%s): %d failing of %d" % (s, info["regime"], sum(1 for x in rows if x["status"] != "skipped_map" and (x["status"] != "match" or (x.get("points") or 0) <= 0)), len(rows)))
    print("\n".join("   " + l for l in lines))
