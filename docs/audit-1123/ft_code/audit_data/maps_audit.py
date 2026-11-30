"""Dataset audit 23 Nov: the reference-map side of every eval set and training source. For each map: bands, dtype, resolution, size, CRS, value range,
sidecar provenance (any .json / .txt / META next to it). Read-only."""
import glob, json, os, sys
import numpy as np, rasterio
S = "/scratch/yashm.iitp/"
maps = {}
for s in ["d1", "p4", "changsha", "20140703t172752_CanyonLands", "20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater", "20190501t210017_YoloCA",
          "20231109t121336_AgulhasBox5ZA", "20231109t121532_AgulhasBox5ZA", "hif_SwartbergBox7ZA", "mt_20210526t225210_ImperialCA", "mt_20210824t104744_KirunaSE",
          "mt_old_20140703172752", "mt_old_20150427171046", "mt_old_20230622114838", "mt_old_20231109121336"]:
    try:
        maps["evalset:" + s] = json.load(open(S + "full_v/eval/maps/%s/config.json" % s))["map"]
    except Exception as e:  # noqa: BLE001
        maps["evalset:" + s] = "ERR " + repr(e)[:80]
maps["dev2 organiser Cartosat-3"] = S + "ideaforge_new_dev_20261117/dev2/2684532111/BAND.tif"
for f in sorted(glob.glob(S + "audit_1121/dev2/**/*.tif", recursive=True))[:6]:
    maps["audit dev2 " + f.split("audit_1121/dev2/")[1]] = f
maps["Merged-Split boson fake-pan"] = S + "Merged-Split/maps/boson/ref.tif"
maps["boson v3 ortho6"] = S + "Merged-Split/raw/boson_real/maps/boson/scenes/2020-11-17/ortho6_core.tif"
maps["HyTES 128k sat sample NAIP"] = None; maps["HyTES 128k sat sample S2"] = None
import csv
for r in csv.DictReader(open(S + "ideaforge_hytes_finetune/manifest.csv")):
    k = "HyTES 128k sat sample " + ("NAIP" if r["sat_source"] == "NAIP" else "S2")
    if maps.get(k) is None:
        maps[k] = S + "ideaforge_hytes_finetune/" + r["sat_map"]
    if maps["HyTES 128k sat sample NAIP"] and maps["HyTES 128k sat sample S2"]:
        break
for k, p in maps.items():
    if not p or p.startswith("ERR"):
        print("%-44s %s" % (k, p)); continue
    try:
        d = rasterio.open(p)
        w = min(d.width, 2000); h = min(d.height, 2000)
        a = d.read(1, window=((d.height // 2 - h // 2, d.height // 2 + h // 2), (d.width // 2 - w // 2, d.width // 2 + w // 2))).astype(float)
        v = a[a > 0]
        side = [os.path.basename(x) for x in glob.glob(os.path.dirname(p) + "/*") if x.endswith((".json", ".txt", ".xml", ".md")) or "META" in x][:6]
        print("%-44s bands %d %s res %.3gx%.3g m size %dx%d (%.1f x %.1f km) crs %s | centre p1/p50/p99 %s | %s | sidecars %s" % (
            k, d.count, d.dtypes[0], d.res[0], d.res[1], d.width, d.height, d.width * d.res[0] / 1000 if d.crs and d.crs.is_projected else 0, d.height * d.res[1] / 1000 if d.crs and d.crs.is_projected else 0,
            d.crs.to_epsg() if d.crs else None, np.percentile(v, [1, 50, 99]).round(0).tolist() if v.size else None, p.replace(S, ""), side))
    except Exception as e:  # noqa: BLE001
        print("%-44s ERROR %s %s" % (k, p, repr(e)[:100]))
