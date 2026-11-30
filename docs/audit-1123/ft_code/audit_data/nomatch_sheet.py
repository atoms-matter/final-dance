"""Part 2 (23 Nov): look at the frames the current best does not answer (d1 22, dev2 10) and, for contrast, frames it answers with 10 points.
Per frame: the query (1-99 % stretch), the query turned north-up (PS: image up = yaw + 180; tilt ignored), and the map around the truth (north-up,
footprint side 320 * alt / fx x 1.4). Sheet: audit_data_1123/nomatch_<set>.jpg."""
import csv, json, math, sys
import numpy as np, cv2, rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
A = "/scratch/yashm.iitp/audit_1121/"; OUT = "/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/"
CFG = {"d1": dict(meta="/scratch/yashm.iitp/full_v/eval/sets/d1raw/metadata.csv", img="/scratch/yashm.iitp/full_v/eval/sets/d1raw/images/",
                  map="/scratch/yashm.iitp/eval_testing/cartosat/ref_full/reference_map/d1/ref.tif"),
       "dev2": dict(meta=A + "dev2/sets/metadata.csv", img=A + "dev2/sets/images/", map=A + "dev2/eval/maps/newdev/pre/fine/reference_map/newdev/ref.tif")}
T = 220


def tile(img):
    return cv2.resize(img, (T, int(T * img.shape[0] / img.shape[1])) if img.shape[1] >= img.shape[0] else (int(T * img.shape[1] / img.shape[0]), T), interpolation=cv2.INTER_AREA)


def pad(img):
    out = np.zeros((T, T), np.uint8); h, w = img.shape[:2]; out[(T - h) // 2:(T - h) // 2 + h, (T - w) // 2:(T - w) // 2 + w] = img; return out


def stretch(a):
    a = a.astype(np.float32); lo, hi = np.percentile(a[a > 0] if (a > 0).any() else a, (1, 99))
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


for s in sys.argv[1:]:
    c = CFG[s]; M = {r["filename"]: r for r in csv.DictReader(open(c["meta"]))}
    R = {json.loads(l)["filename"]: json.loads(l) for l in open(A + "runs/%s_gate20/rows.jsonl" % s)}
    none = [f for f, x in R.items() if x["status"] != "match"]
    ok = [f for f, x in R.items() if x["status"] == "match" and x.get("points") == 10][:4]
    d = rasterio.open(c["map"]); tr = Transformer.from_crs("EPSG:4326", d.crs, always_xy=True)
    rows = []
    for f in none + ok:
        m = M[f]; alt, fx = float(m["alt"]), float(m["cam_fx"]); yaw = float(m["yaw"])
        q = stretch(cv2.imread(c["img"] + f, cv2.IMREAD_UNCHANGED))
        ang = -(yaw + 180.0)   # rotate so that north is up (cv2: positive = counter-clockwise)
        hh, ww = q.shape; Mr = cv2.getRotationMatrix2D((ww / 2, hh / 2), -ang, 1.0)
        cs, sn = abs(Mr[0, 0]), abs(Mr[0, 1]); nw, nh = int(hh * sn + ww * cs), int(hh * cs + ww * sn); Mr[0, 2] += nw / 2 - ww / 2; Mr[1, 2] += nh / 2 - hh / 2
        qn = cv2.warpAffine(q, Mr, (nw, nh))
        x, y = tr.transform(float(m["lon_gtruth"]), float(m["lat_gtruth"])); side = 320 * alt / fx * 1.4
        win = from_bounds(x - side / 2, y - side / 2, x + side / 2, y + side / 2, d.transform)
        mp = d.read(1, window=win, boundless=True, fill_value=0, out_shape=(T, T))
        mp = stretch(mp)
        lab = "%s alt %.0f %s" % (f[:8], alt, "NONE" if f in none else "OK10")
        row = np.hstack([pad(tile(q)), pad(tile(qn)), pad(mp)])
        cv2.putText(row, lab, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1)
        rows.append(row)
    sheet = np.vstack(rows)
    cv2.imwrite(OUT + "nomatch_%s.jpg" % s, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(s, "none", len(none), "sheet rows", len(rows))
