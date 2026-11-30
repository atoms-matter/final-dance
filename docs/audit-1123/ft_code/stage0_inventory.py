"""Stage 0.1 / 0.2: inventory and quality flags of the 128,457-frame HyTES fine-tuning set (ideaforge_hytes_finetune/manifest.csv). CPU, read-only.
Per frame (flags, nothing dropped): map resolution and date gap (sat/<id>.json), map usable at the matching gsd (Sentinel-2 10 m only if the matching gsd >= 6.7 m/px; NAIP
always), water / wetland share, low thermal contrast (scene_std_K < 0.8), map coverage, footprint overlap with the previous frame of the segment (near-duplicates).
Per site: centre, and the distance to the nearest other site (geographic leakage between splits).
  stage0_inventory.py OUTDIR"""
import glob, json, os, sys
import numpy as np, pandas as pd
R = "/scratch/yashm.iitp/ideaforge_hytes_finetune/"; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
m = pd.read_csv(R + "manifest.csv", low_memory=False)
m["_idx"] = m.filename.str.extract(r"_(\d+)\.png$", expand=False).astype(float).fillna(-1).astype(int)
# map metadata
S = {}
for f in glob.glob(R + "sat/*.json"):
    j = json.load(open(f))
    dates = j.get("dates") or [s[1] for s in j.get("scenes", [])]
    S["sat/" + os.path.basename(f)[:-5] + ".tif"] = dict(map_res_m=float(j.get("res_m", np.nan)), map_date=min(dates) if dates else None, flight_date=j.get("flight_date"), map_source=j.get("source"))
M = pd.DataFrame.from_dict(S, orient="index"); m = m.join(M, on="sat_map")
m["date_gap_days"] = (pd.to_datetime(m.flight_date) - pd.to_datetime(m.map_date)).dt.days.abs()
m["match_gsd"] = np.clip(m.agl_m / m.cam_fx / 1.5, 0.5, 8.0)
m["map_ok"] = (m.map_source == "NAIP") | (m.match_gsd >= 6.7)
m["water"] = m.wc_water.fillna(0) + m.wc_wetland.fillna(0)
m["low_contrast"] = m.scene_std_K < 0.8
# near-duplicates: ground distance to the previous frame of the segment vs the footprint length
lat0 = np.radians(m.lat_gtruth)
m = m.sort_values(["source", "_idx"])
dn = m.groupby("source").lat_gtruth.diff() * 111320.0; de = m.groupby("source").lon_gtruth.diff() * 111320.0 * np.cos(lat0)
m["step_m"] = np.hypot(dn, de)
m["foot_m"] = m.agl_m * m.width / m.cam_fx                                    # footprint width on flat ground (nadir)
m["overlap_prev"] = np.clip(1 - m.step_m / m.foot_m, 0, 1)
m.to_csv(out + "/frames_flags.csv.gz", index=False)
# per segment
seg = m.groupby("source").agg(site=("site", "first"), split=("split", "first"), origin=("origin", "first"), frames=("frame", "size"), h_min=("agl_m", "min"),
                              h_med=("agl_m", "median"), h_max=("agl_m", "max"), fx=("cam_fx", "median"), map_source=("map_source", "first"), map_res_m=("map_res_m", "first"),
                              date_gap_days=("date_gap_days", "first"), map_ok=("map_ok", "mean"), water=("water", "mean"), low_contrast=("low_contrast", "mean"),
                              terrain=("terrain", lambda x: x.value_counts().index[0]), overlap_med=("overlap_prev", "median"), step_med=("step_m", "median"))
seg.to_csv(out + "/segments_inventory.csv")
# per site and leakage
site = m.groupby("site").agg(lat=("lat_gtruth", "median"), lon=("lon_gtruth", "median"), frames=("frame", "size"), segments=("source", "nunique"),
                             splits=("split", lambda x: ",".join(sorted(x.unique()))))
la, lo = np.radians(site.lat.values), np.radians(site.lon.values)
D = 6371.0 * np.arccos(np.clip(np.sin(la)[:, None] * np.sin(la)[None] + np.cos(la)[:, None] * np.cos(la)[None] * np.cos(lo[:, None] - lo[None]), -1, 1))
np.fill_diagonal(D, np.inf); site["nearest_site"] = site.index.values[D.argmin(1)]; site["nearest_km"] = D.min(1)
site.to_csv(out + "/sites.csv")
# report
print("frames %d, segments %d, sites %d" % (len(m), m.source.nunique(), m.site.nunique()))
print("\nsplit x origin (frames):"); print(pd.crosstab(m.split, m.origin, margins=True))
print("\nmap usable at matching gsd: %.3f of frames (NAIP %.3f, S2 %.3f)" % (m.map_ok.mean(), (m.map_source == "NAIP").mean(), (m.map_source != "NAIP").mean()))
print("map resolution (frames):", m.map_res_m.value_counts().to_dict())
print("flight-to-map date gap, days: median %.0f p90 %.0f max %.0f; > 3 years %.3f of frames" % (m.date_gap_days.median(), m.date_gap_days.quantile(.9), m.date_gap_days.max(), (m.date_gap_days > 1095).mean()))
print("water/wetland > 0.2: %.3f | low contrast: %.3f" % ((m.water > 0.2).mean(), m.low_contrast.mean()))
print("overlap with previous frame: median %.2f, > 0.7 for %.3f of frames, > 0.9 for %.3f" % (m.overlap_prev.median(), (m.overlap_prev > 0.7).mean(), (m.overlap_prev > 0.9).mean()))
print("\nusable for fine training (map_ok, water <= 0.2, not low contrast) by height band and split:")
u = m[m.map_ok & (m.water <= 0.2) & ~m.low_contrast]
print(pd.crosstab(u.band, u.split, margins=True))
print("\nsites closer than 10 km to a site of ANOTHER split:")
names = site.index.values
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        if D[i, j] < 10 and site.splits.iloc[i] != site.splits.iloc[j]:
            print("  %s (%s) - %s (%s): %.1f km" % (names[i], site.splits.iloc[i], names[j], site.splits.iloc[j], D[i, j]))
print("\nsites in more than one split:", site[site.splits.str.contains(",")].index.tolist())
