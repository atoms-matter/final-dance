"""hif_fine_v1: land-only, re-split view of hif_merged for FINE MATCHER work. Reads hif_merged/*/metadata.csv, writes manifest.csv here. Changes nothing else.
Rules (13 Nov 2026):
  dropped  : water + wetland share of the frame's footprint > 0.20 (removes the whole Water_Wetland class); site HytesTestBoxZA (user decision: performed badly; its label check was 'inconsistent', 81 m offset)
  split    : by whole site. bench = the benchmark scenes (never train): MeteorCrater, YoloCA, ControlledRelease, AgulhasBox5ZA, CanyonLands.
             test (blind) and val = sites below; everything else train.
  flags    : low_contrast (scene_std_K < 0.8), ref_ok (NAIP always; Sentinel-2 only where matching gsd = agl/fx/1.5 >= 6.7 m/px),
             label_status / off_east_m / off_south_m / label_mad_m from the earlier per-line label checks (unchecked where none exists),
             fine_pos_ok = ref_ok and not low_contrast and label_status in (ok, unchecked)."""
import pandas as pd, numpy as np, glob, json, os, re
R = "/scratch/yashm.iitp/"; O = R + "hif_fine_v1/"
d = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob(R + "hif_merged/*/metadata.csv")], ignore_index=True); n0 = len(d)
d["wet"] = d.wc_water + d.wc_wetland
drop_w = d.wet > 0.20; drop_s = d.site.eq("HytesTestBoxZA")
log = dict(start=n0, dropped_water=int(drop_w.sum()), dropped_site_HytesTestBoxZA=int((drop_s & ~drop_w).sum()))
d = d[~drop_w & ~drop_s].reset_index(drop=True)
BENCH = ["MeteorCrater", "YoloCA", "ControlledRelease", "AgulhasBox5ZA", "CanyonLands", "FeedlotsSouth"]   # FeedlotsSouth is 4.9 km from ControlledRelease
TEST = ["HillerMountains", "GrandBlanco", "NSanJacinto", "TrevisoIT", "SwartbergBox7ZA", "CederbergBox8ZA", "MohaveAZ", "YavapaiAZ"]
VAL = ["LaPlata", "AlisoCanyonNHigh", "TargetArea4", "PaduaIT", "WinelandsBox2ZA"]
d["split_old"] = d.split
d["split"] = np.where(d.site.isin(BENCH), "bench", np.where(d.site.isin(TEST), "test", np.where(d.site.isin(VAL), "val", "train")))
d["match_gsd"] = np.clip(d.agl_m / d.cam_fx / 1.5, 0.5, 8.0)
d["ref_ok"] = (d.sat_source == "NAIP") | (d.match_gsd >= 6.7)
d["low_contrast"] = d.scene_std_K < 0.8
RANK = {"ok": 0, "unverified": 1, "inconsistent": 2}
cal = {}
for f in glob.glob(R + "fine_retrieval_fine_tuning/pairs_*/*/*/calib.json"):
    line = f.split("/")[-2]; j = json.load(open(f))
    for v in j.values():
        if isinstance(v, dict) and "status" in v and (line not in cal or RANK[v["status"]] > RANK[cal[line]["status"]]): cal[line] = v   # the worst verdict of any check wins
key = lambda s: re.sub(r"[^0-9]", "", re.search(r"(\d{8}t\d{6})", str(s)).group(1)) if re.search(r"(\d{8}t\d{6})", str(s)) else None
ck = {key(k): v for k, v in cal.items()}
lk = d.line_id.map(key)
d["label_status"] = lk.map(lambda k: ck[k]["status"] if k in ck else "unchecked")
for c, s in (("off_east_m", "offset_east_m"), ("off_south_m", "offset_south_m"), ("label_mad_m", "mad_m")):
    d[c] = lk.map(lambda k: ck.get(k, {}).get(s, np.nan))
d["fine_pos_ok"] = d.ref_ok & ~d.low_contrast & d.label_status.isin(["ok", "unchecked"])
os.makedirs(O, exist_ok=True); d.to_csv(O + "manifest.csv", index=False)
pd.set_option("display.width", 200)
print(log, "kept", len(d))
print(d.split.value_counts().to_dict()); print("sites per split", d.groupby("split").site.nunique().to_dict())
d["hband"] = pd.cut(d.agl_m, [0, 500, 1000, 1500, 2000, 2500, 3001], labels=["300-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500-3000"])
print("\nall kept: split x band"); print(pd.crosstab(d.split, d.hband))
print("\nfine_pos_ok: split x band"); print(pd.crosstab(d[d.fine_pos_ok].split, d[d.fine_pos_ok].hband))
print("\nfine_pos_ok by source", d[d.fine_pos_ok].sat_source.value_counts().to_dict(), "| label_status", d.label_status.value_counts().to_dict())
print("lines: total", d.line_id.nunique(), "checked", d[d.label_status != "unchecked"].line_id.nunique())
# geographic leakage: nearest distance between frames of different splits, per site pair
c = d.groupby(["site", "split"]).agg(lat=("lat_gtruth", "mean"), lon=("lon_gtruth", "mean")).reset_index()
bad = []
for i, a in c.iterrows():
    for j, b in c.iterrows():
        if i < j and a.split != b.split:
            A, B = d[d.site == a.site], d[d.site == b.site]
            if abs(a.lat - b.lat) > 1 or abs(a.lon - b.lon) > 1: continue
            la, lo = A.lat_gtruth.values[::20, None], A.lon_gtruth.values[::20, None]
            dist = np.hypot((la - B.lat_gtruth.values[None, ::20]) * 111.32, (lo - B.lon_gtruth.values[None, ::20]) * 111.32 * np.cos(np.radians(a.lat))).min()
            if dist < 10: bad.append((a.site, a.split, b.site, b.split, round(float(dist), 1)))
print("\ncross-split site pairs closer than 10 km:", bad)
