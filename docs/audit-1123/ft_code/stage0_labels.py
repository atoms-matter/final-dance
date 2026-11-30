"""Stage 0.3d: ground-truth labels for every frame of the HyTES fine-tuning set. Rules fixed before the full measurement was read:
The truth (lat_gtruth, lon_gtruth, pose) is exact relative to HyTES's own geolocation; the map differs from it by a constant shift per flight segment plus ~1.5 px real
frame-to-frame jitter (stage0_jitter.py). So label = truth pose moved by a shift (east, north metres):
  per segment: line shift = median over QUALITY frames (map usable at the matching gsd, water <= 0.2, not low contrast, CFOG best / second peak >= 1.2);
               segment OK if >= 10 quality frames, von Neumann ratio of the quality shifts >= 1.0 on both axes (no drift), median |rot| <= 0.5 deg, median |scale - 1| <= 0.015.
  per frame:   verified = segment OK, quality frame, |frame shift - line shift| <= 5 px  -> the frame's own shift, uncertainty 0.5 px
               line     = segment OK, not a quality frame                               -> the line shift, uncertainty 1.5 px (the measured jitter)
               outlier  = segment OK, quality frame, > 5 px from the line               -> the line shift, flagged (CFOG locked on a look-alike, or a real local error)
               none     = segment not OK                                                -> no label
  relief flag: quarter residual > 2 px (one homography does not fit the frame: terrain relief).
Output: stage0/labels_v2.csv (one row per frame of the manifest: label_status, shift_e_m, shift_n_m, unc_px, relief, + the frame / segment measurements).
  stage0_labels.py STAGE0_DIR"""
import glob, json, sys
import numpy as np, pandas as pd

D = sys.argv[1].rstrip("/") + "/"
R = pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in sorted(glob.glob(D + "offset_full_*.jsonl"))], ignore_index=True)
print("measured rows", len(R), "| skipped", int(R.skip.notna().sum()) if "skip" in R else 0, R.skip.value_counts().to_dict() if "skip" in R else "")
F = pd.read_csv(D + "frames_flags.csv.gz", low_memory=False)
m = F.merge(R.drop(columns=[c for c in ("site", "origin", "h", "sat", "source") if c in R]), left_on="filename", right_on="name", how="left")
m["measured"] = m.du.notna()
m["ratio"] = m.top / m.second
m["quality"] = m.measured & m.map_ok & (m.water <= 0.2) & ~m.low_contrast & (m.ratio >= 1.2)
seg = []
for s, d in m.groupby("source"):
    q = d[d.quality].sort_values("_idx")
    row = dict(source=s, frames=len(d), measured=int(d.measured.sum()), quality=len(q))
    if len(q):
        e, n = (q.de_m / q.g).values, (q.dn_m / q.g).values
        def vn(x):
            x = np.clip(x - np.median(x), -6, 6)
            return float(np.mean(np.diff(x) ** 2) / np.var(x)) if len(x) > 2 and np.var(x) > 1e-9 else np.nan
        row.update(line_e_m=float(q.de_m.median()), line_n_m=float(q.dn_m.median()), vn_e=vn(e), vn_n=vn(n), rot=float(q.rot_deg.abs().median()),
                   scale_err=float((q.scale - 1).abs().median()), jitter_px=float(np.median(np.hypot(e - np.median(e), n - np.median(n)))))
    fails = [k for k, bad in (("quality<10", len(q) < 10), ("drift", min(row.get("vn_e", 9), row.get("vn_n", 9)) < 1.0),
                              ("rot", row.get("rot", 0) > 0.5), ("scale", row.get("scale_err", 0) > 0.015)) if bad]
    row.update(seg_ok=not fails, seg_fails=",".join(fails)); seg.append(row)
S = pd.DataFrame(seg); S.to_csv(D + "segments_v2.csv", index=False)
m = m.merge(S[["source", "seg_ok", "seg_fails", "line_e_m", "line_n_m"]], on="source", how="left")
dist = np.hypot(m.de_m - m.line_e_m, m.dn_m - m.line_n_m) / m.g
m["label_status"] = np.select([~m.seg_ok.fillna(False).astype(bool), m.quality & (dist <= 5), m.quality & (dist > 5)], ["none", "verified", "outlier"], "line")
use_frame = m.label_status.eq("verified")
m["shift_e_m"] = np.where(use_frame, m.de_m, m.line_e_m); m["shift_n_m"] = np.where(use_frame, m.dn_m, m.line_n_m)
m["unc_px"] = np.select([m.label_status.eq("verified"), m.label_status.isin(["line", "outlier"])], [0.5, 1.5], np.nan)
m["relief"] = m.quad_resid_px > 2.0
m.loc[m.label_status.eq("none"), ["shift_e_m", "shift_n_m"]] = np.nan
keep = ["frame", "filename", "source", "site", "split", "origin", "band", "agl_m", "terrain", "map_source", "map_res_m", "match_gsd", "map_ok", "water", "low_contrast",
        "date_gap_days", "overlap_prev", "_idx", "measured", "quality", "de_m", "dn_m", "ratio", "z", "rot_deg", "scale", "quad_resid_px", "relief",
        "seg_ok", "seg_fails", "line_e_m", "line_n_m", "label_status", "shift_e_m", "shift_n_m", "unc_px"]
m[[c for c in keep if c in m]].to_csv(D + "labels_v2.csv.gz", index=False)
print("\nsegments: %d, ok %d; why not ok: %s" % (len(S), S.seg_ok.sum(), pd.Series([f for x in S.seg_fails if x for f in x.split(",")]).value_counts().to_dict()))
ok = S[S.seg_ok]; sh = np.hypot(ok.line_e_m, ok.line_n_m)
print("line shift of ok segments, m: median %.1f p90 %.1f max %.1f | jitter px median %.2f | rot median %.2f deg | scale err median %.4f" % (
    sh.median(), sh.quantile(.9), sh.max(), ok.jitter_px.median(), ok.rot.median(), ok.scale_err.median()))
print("\nlabel status (frames):", m.label_status.value_counts().to_dict(), "| relief flag:", int(m.relief.sum()))
u = m[m.label_status.isin(["verified", "line"]) & m.map_ok & (m.water <= 0.2) & ~m.low_contrast]
print("\nUSABLE labelled frames (verified or line, map usable, water <= 0.2, not low contrast): %d" % len(u))
print(pd.crosstab(u.band, u.label_status, margins=True))
print(pd.crosstab(u.terrain, u.map_source, margins=True))
