"""Real-data check of the GLO-30 height above ground (audit 19 Nov, terrain section T1).
For every answered frame of a run made WITHOUT the DEM (the query resized for `alt`), the matched image scale gives the true height above the
ground under the image centre:  h_img = alt * ray_scale_raw  (debug.answer.height_match).  GLO-30 gives  h_dem = alt + alt_takeoff_pt_dem - DEM(ground point).
Reports the ratio h_img / h_dem (median, robust spread, outliers) and the implied take-off elevation  elev_img = DEM(ground) + h_img - alt  vs the CSV value.
Only correct answers (err <= 2 sigma, so the match is real) with >= MIN_INL inliers are used.
Usage: python dem_check.py RUN.jsonl METADATA.csv DEM_DIR OUT.json"""
import csv, json, math, statistics as st, sys
sys.path.insert(0, "/home/obliviontrek/Desktop/Nadir-audit/current_best/engine/fine_bs")
from nadir.dem_height import GroundHeight
run, meta, demdir, out = sys.argv[1:5]
MIN_INL = 145
M = {r["filename"]: r for r in csv.DictReader(open(meta))}
D = GroundHeight(demdir)
rows = []
for l in open(run):
    x = json.loads(l); f = x["filename"]; m = M.get(f)
    a = ((x.get("debug") or {}).get("fine") or {}).get("answer")
    if not m or not isinstance(a, dict) or x.get("status") != "match" or x.get("err_m") is None:
        continue
    alt, fx = float(m["alt"]), float(m["cam_fx"]); sg = math.hypot(8, 3 * max(alt, 100) / fx)
    hm = a.get("height_match") or {}; raw = hm.get("ray_scale_raw"); gl = (a.get("ray") or {}).get("ground_lat"); gn = (a.get("ray") or {}).get("ground_lon")
    if raw is None or gl is None or x["err_m"] > 2 * sg or (a.get("inliers") or 0) < MIN_INL:
        continue
    g = D.ground(gl, gn); gt = D.ground(float(m["lat_gtruth"]), float(m["lon_gtruth"]))
    if g is None:
        continue
    el = float(m["alt_takeoff_pt_dem"]); h_img = alt * raw; h_dem = alt + el - g
    rows.append(dict(f=f, alt=alt, raw=raw, h_img=h_img, h_dem=h_dem, ratio=h_img / h_dem, dz=h_img - h_dem, elev_img=g + h_img - alt, elev_csv=el, g=g, g_uav=gt, tilt=a.get("tilt_deg"), inl=a.get("inliers")))
def rob(v):
    v = sorted(v); med = st.median(v); mad = st.median([abs(t - med) for t in v]) * 1.4826; return med, mad
res = dict(run=run, n=len(rows))
for lo, hi in ((0, 200), (200, 500), (500, 1000), (1000, 3100), (0, 3100)):
    s = [r for r in rows if lo <= r["alt"] < hi]
    if len(s) < 5:
        continue
    mr, sr = rob([r["ratio"] for r in s]); mz, sz = rob([r["dz"] for r in s]); me, se = rob([r["elev_img"] for r in s])
    r1 = rob([r["raw"] for r in s])
    out_n = sum(abs(r["ratio"] - mr) > 4 * max(sr, 0.005) for r in s)
    res[f"{lo}-{hi}"] = dict(n=len(s), ratio_med=round(mr, 4), ratio_robsd=round(sr, 4), raw_med=round(r1[0], 4), dz_med_m=round(mz, 2), dz_robsd_m=round(sz, 2),
                             elev_img_med=round(me, 2), elev_img_robsd=round(se, 2), elev_csv=s[0]["elev_csv"], outliers_4sd=out_n,
                             terrain_range_m=round(max(r["g"] for r in s) - min(r["g"] for r in s), 1), dem_vs_alt_frac_med=round(st.median([abs(r["h_dem"] / r["alt"] - 1) for r in s]), 4))
    print(f"{lo}-{hi}", res[f"{lo}-{hi}"])
json.dump(dict(summary=res, rows=rows), open(out, "w"), indent=0)
