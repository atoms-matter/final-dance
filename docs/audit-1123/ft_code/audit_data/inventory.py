"""Dataset audit 23 Nov, part 1a: metadata-only inventory of every dataset we train, screen, select or evaluate on, read from the SOURCE files.
Per dataset (and per group inside it): frames, height above take-off / ground (percentiles, bands), gsd of the 320-px frame (alt / fx), camera fx,
|pitch| / |roll|, region (centroid, bbox), day / night (from the source's own time field: local solar hour, file-name day/night tag, or truth flag;
'unknown' if the source has none), split / role. Writes audit_data_1123/inventory.json + a printed table. Read-only on every source."""
import csv, glob, gzip, json, math, os, re, collections
import numpy as np

S = "/scratch/yashm.iitp/"; OUT = S + "hif_fine_v1/audit_data_1123/"
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 2000), (2000, 2500), (2500, 3200)]


def bandname(h):
    for a, b in BANDS:
        if a <= h < b:
            return "%d-%d" % (a, b)
    return "other"


def solar_day(utc_hhmmss, lon):
    """local solar hour from a UTC time and longitude; day = 7-17 h, night = < 5 or > 20 h (dawn / dusk in between)."""
    h = (utc_hhmmss + lon / 15.0) % 24
    return h, ("day" if 7 <= h <= 17 else "night" if (h < 5 or h > 20) else "twilight")


def summ(rows):
    """rows: dicts with alt, fx, pitch, roll, lat, lon, dn (day/night/twilight/unknown), grp"""
    a = np.array([r["alt"] for r in rows], float); fx = np.array([r["fx"] for r in rows], float)
    g = a / fx
    pr = np.array([max(abs(((r["pitch"] + 180) % 360) - 180), 0) for r in rows]); rl = np.array([abs(((r["roll"] + 180) % 360) - 180) for r in rows])
    la = np.array([r["lat"] for r in rows]); lo = np.array([r["lon"] for r in rows])
    return dict(n=len(rows), alt_pct=[round(float(x)) for x in np.percentile(a, [0, 10, 50, 90, 100])],
                bands=dict(collections.Counter(bandname(x) for x in a)), gsd_pct=[round(float(x), 2) for x in np.percentile(g, [0, 10, 50, 90, 100])],
                fx=sorted({round(float(x), 1) for x in fx})[:6], abs_pitch_p90=round(float(np.percentile(pr, 90)), 1), abs_roll_p90=round(float(np.percentile(rl, 90)), 1),
                centroid=[round(float(la.mean()), 3), round(float(lo.mean()), 3)], bbox_km=[round(float((la.max() - la.min()) * 111.0), 1), round(float((lo.max() - lo.min()) * 111.0 * math.cos(math.radians(la.mean()))), 1)],
                daynight=dict(collections.Counter(r["dn"] for r in rows)), groups=dict(collections.Counter(r["grp"] for r in rows).most_common(12)))


def fl(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return d


def from_dev_csv(path, grp_fn=lambda r: "", dn_fn=lambda r: "unknown"):
    out = []
    for r in csv.DictReader(open(path)):
        out.append(dict(alt=fl(r["alt"]), fx=fl(r["cam_fx"], 200.0), pitch=fl(r["pitch"]), roll=fl(r["roll"]), lat=fl(r["lat_gtruth"]), lon=fl(r["lon_gtruth"]), dn=dn_fn(r), grp=grp_fn(r)))
    return out


def hytes_dn_from_name(name, lon):
    m = re.search(r"(20\d\d)[_]?(\d\d)[_]?(\d\d)[t_](\d\d)(\d\d)(\d\d)", name)
    if not m:
        return "unknown"
    hh = int(m.group(4)) + int(m.group(5)) / 60.0
    return solar_day(hh, lon)[1]


D = {}
# 1. HyTES stage-0 superset (team build), 128,457 frames
rows = []
for r in csv.DictReader(open(S + "ideaforge_hytes_finetune/manifest.csv")):
    h = fl(r["local_solar_hour"], -1)
    dn = "unknown" if h < 0 else ("day" if 7 <= h <= 17 else "night" if (h < 5 or h > 20) else "twilight")
    rows.append(dict(alt=fl(r["agl_m"]), fx=fl(r["cam_fx"], 200.0), pitch=fl(r["pitch"]), roll=fl(r["roll"]), lat=fl(r["lat_gtruth"]), lon=fl(r["lon_gtruth"]), dn=dn, grp=r["origin"] + "|" + r["sat_source"]))
D["hytes_finetune_128k (all)"] = summ(rows)
# 1b. stage-0 verified pool, per stage-0 split
lab = {}
with gzip.open(S + "hif_fine_v1/stage0/labels_v2.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        lab[r["filename"]] = r
man = {r["filename"]: r for r in csv.DictReader(open(S + "ideaforge_hytes_finetune/manifest.csv"))}
spl = {}
with gzip.open(S + "hif_fine_v1/stage0/frames_split_labels.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        spl[r["filename"]] = r.get("split")
for sp in ("train", "dev", "test"):
    rr = []
    for fn, l in lab.items():
        if l["label_status"] != "verified" or spl.get(fn) != sp:
            continue
        m = man.get(fn)
        if not m:
            continue
        h = fl(m["local_solar_hour"], -1)
        rr.append(dict(alt=fl(m["agl_m"]), fx=fl(m["cam_fx"], 200.0), pitch=fl(m["pitch"]), roll=fl(m["roll"]), lat=fl(m["lat_gtruth"]), lon=fl(m["lon_gtruth"]),
                       dn="unknown" if h < 0 else ("day" if 7 <= h <= 17 else "night" if (h < 5 or h > 20) else "twilight"), grp=m["sat_source"] + "|" + m["terrain"]))
    if rr:
        D["stage0 verified %s" % sp] = summ(rr)
D["_stage0_label_status_counts"] = dict(collections.Counter(l["label_status"] for l in lab.values()))
# 2. hytes2boson_out
rows = []
for r in csv.DictReader(open(S + "hytes2boson_out/meta_all.csv")):
    h = fl(r.get("local_solar_hour"), -1)
    rows.append(dict(alt=fl(r["agl_m"] or r["alt"]), fx=fl(r["cam_fx"], 200.0), pitch=fl(r["pitch"]), roll=fl(r["roll"]), lat=fl(r["lat_gtruth"]), lon=fl(r["lon_gtruth"]),
                     dn="unknown" if h < 0 else ("day" if 7 <= h <= 17 else "night" if (h < 5 or h > 20) else "twilight"), grp=r.get("registration", "")))
D["hytes2boson_out"] = summ(rows)
# 3. hif_best
rows = []
for m in glob.glob(S + "hif_best/*/*/meta.csv"):
    for r in csv.DictReader(open(m)):
        h = fl(r.get("local_solar_hour"), -1)
        rows.append(dict(alt=fl(r.get("agl_m") or r["alt"]), fx=fl(r["cam_fx"], 200.0), pitch=fl(r["pitch"]), roll=fl(r["roll"]), lat=fl(r["lat_gtruth"]), lon=fl(r["lon_gtruth"]),
                         dn="unknown" if h < 0 else ("day" if 7 <= h <= 17 else "night" if (h < 5 or h > 20) else "twilight"), grp=m.split("/")[-3]))
D["hif_best"] = summ(rows)
# 4. Merged-Split per source x split
ms = list(csv.DictReader(open(S + "Merged-Split/metadata.csv")))
for key in sorted({(r["source"], r["split"]) for r in ms}):
    rr = []
    for r in ms:
        if (r["source"], r["split"]) != key:
            continue
        dn = "unknown"
        if r["source"] == "thermal_uav":
            dn = "day" if "_day_" in r["filename"] or "day" in r.get("orig_path", "") else "night" if "night" in r["filename"] + r.get("orig_path", "") else "unknown"
        elif r["source"] == "boson_real":
            dn = "night (README: night flights)"
        rr.append(dict(alt=fl(r["alt"]), fx=fl(r["cam_fx"]), pitch=fl(r["pitch"]), roll=fl(r["roll"]), lat=fl(r["lat_gtruth"]), lon=fl(r["lon_gtruth"]), dn=dn, grp=r["group"]))
    D["Merged-Split %s %s" % key] = summ(rr)
# 5. Thermal-UAV (NUDT) frames.csv: all frames, s250's training roles
rows = []
for r in csv.DictReader(open(S + "thermal_uav/ftlow/frames.csv")):
    rows.append(dict(alt=fl(r["rel"]), fx=2000.0 / 4.0, pitch=0, roll=0, lat=fl(r["lat"]), lon=fl(r["lon"]), dn="day" if r["day"] == "True" else "night", grp=r["split"] + "|" + r["role"] + "|" + r["area"]))
D["thermal_uav ftlow frames (fx at 320 px)"] = summ(rows)
# 6. pipeline evaluation sets
SETS = S + "full_v/eval/sets/"
OWN = ["20140703t172752_CanyonLands_tc", "20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater_tc", "20150428t191950_ControlledRelease", "20190501t210017_YoloCA_tc",
       "20231109t121336_AgulhasBox5ZA_tc", "20231109t121532_AgulhasBox5ZA_tc", "hif_SwartbergBox7ZA_tc", "mt_train_20210526t225210_ImperialCA_s0", "mt_train_20210824t104744_KirunaSE_s0",
       "mt_train_old_20140703172752_s0", "mt_train_old_20150427171046_s0", "mt_train_old_20230622114838_s0", "mt_train_old_20231109121336_s0", "P4_val300", "tuav_val"]
for s in OWN + ["d1raw", "tuav_test", "P4_test300"]:
    p = SETS + s + "/metadata.csv"
    if s.startswith("tuav"):
        dnf = lambda r: "day" if "_day_" in r["filename"] else "night" if "_night_" in r["filename"] else "unknown"
        gf = lambda r: re.search(r"_(city\d|village\d)_", r["filename"]).group(1) if re.search(r"_(city\d|village\d)_", r["filename"]) else "?"
    elif s.startswith("P4"):
        tr = json.load(open("/scratch/yashm.iitp/thermal_uav/p4data/p4/sets/%s/truth.json" % s.split("_")[1])) if os.path.exists("/scratch/yashm.iitp/thermal_uav/p4data/p4/sets/%s/truth.json" % s.split("_")[1]) else {}
        dnf = lambda r, tr=tr: ("day" if tr.get(os.path.splitext(r["filename"])[0], {}).get("day") else "night") if tr.get(os.path.splitext(r["filename"])[0]) else "unknown"
        gf = lambda r: ""
    elif s == "d1raw":
        dnf = lambda r: "unknown (no time field)"; gf = lambda r: ""
    else:
        dnf = lambda r, s=s: hytes_dn_from_name(s, fl(r["lon_gtruth"])); gf = lambda r: ""
    try:
        D["set " + s] = summ(from_dev_csv(p, gf, dnf))
    except Exception as e:  # noqa: BLE001
        D["set " + s] = dict(error=repr(e)[:200])
D["set dev2"] = summ(from_dev_csv(S + "audit_1121/dev2/sets/metadata.csv", dn_fn=lambda r: "unknown (no time field)"))
os.makedirs(OUT, exist_ok=True)
json.dump(D, open(OUT + "inventory.json", "w"), indent=1)
for k, v in D.items():
    if k.startswith("_"):
        print(k, v); continue
    if "error" in v:
        print("%-46s ERROR %s" % (k, v["error"])); continue
    print("%-46s n %6d | alt %s | gsd %s | fx %s | |pitch|p90 %s |roll|p90 %s | %s | %s km | dn %s" % (k, v["n"], v["alt_pct"], v["gsd_pct"], v["fx"][:3], v["abs_pitch_p90"], v["abs_roll_p90"], v["centroid"], v["bbox_km"], v["daynight"]))
    print("%46s bands %s | groups %s" % ("", v["bands"], dict(list(v["groups"].items())[:6])))
