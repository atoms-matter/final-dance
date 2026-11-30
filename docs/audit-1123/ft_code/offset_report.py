"""Stage 0.3b: per flight segment, the truth-to-map shift from hif_offset.py's frames, and whether a single shift is a valid correction.
Per segment: robust shift (median east / north, m and px), spread of the frames around it (MAD, px), drift along the line (shift at the end minus at the start, from a
robust line fit vs frame index, px), rotation / scale / quarter residual (is a pure shift enough?), agreement (share of frames within 2 px of the segment shift).
Gates (written before looking at the full run): >= 10 measured frames; spread (robust sigma per axis, 1.4826 x MAD, the larger axis) <= 1.5 px; drift <= 2 px; median |rot| <= 0.5 deg, median |scale - 1| <= 0.015;
agreement >= 0.6. A segment passing all gates gets status ok; otherwise the failing gates are listed.
  offset_report.py IN.jsonl OUT.csv"""
import json, sys
import numpy as np, pandas as pd

R = pd.DataFrame([json.loads(l) for l in open(sys.argv[1])])
skips = R[R.get("skip").notna()] if "skip" in R else R.iloc[:0]
R = R[R.get("skip").isna()] if "skip" in R else R
print("frames measured %d, skipped %d %s" % (len(R), len(skips), skips.skip.value_counts().to_dict() if len(skips) else ""))
rows = []
for s, d in R.groupby("source"):
    d = d.sort_values("idx"); g = d.g.median()
    me, mn = d.de_m.median(), d.dn_m.median()
    dist = np.hypot(d.de_m - me, d.dn_m - mn) / d.g                     # px from the segment shift
    ex, ny = (d.de_m - me) / d.g, (d.dn_m - mn) / d.g
    mad = float(max(np.median(np.abs(ex)), np.median(np.abs(ny))) * 1.4826)      # robust sigma per axis (px), the larger one; a single frame's measurement scatter
    agree = float((dist <= 2.0).mean())
    drift = np.nan
    if len(d) >= 6:
        x = (d.idx - d.idx.min()) / max(d.idx.max() - d.idx.min(), 1)
        ok = dist <= np.percentile(dist, 80)
        pe = np.polyfit(x[ok], d.de_m[ok], 1)[0]; pn = np.polyfit(x[ok], d.dn_m[ok], 1)[0]
        drift = float(np.hypot(pe, pn) / g)
    rot = float(d.rot_deg.abs().median()) if "rot_deg" in d and d.rot_deg.notna().any() else np.nan
    sc = float((d.scale - 1).abs().median()) if "scale" in d and d.scale.notna().any() else np.nan
    qres = float(d.quad_resid_px.median()) if "quad_resid_px" in d and d.quad_resid_px.notna().any() else np.nan
    fails = [n for n, bad in (("n<10", len(d) < 10), ("spread", mad > 1.5), ("drift", drift > 2.0 if np.isfinite(drift) else False),
                              ("rot", rot > 0.5 if np.isfinite(rot) else False), ("scale", sc > 0.015 if np.isfinite(sc) else False), ("agree", agree < 0.6)) if bad]
    rows.append(dict(source=s, site=d.site.iloc[0], sat=d.sat.iloc[0], origin=d.origin.iloc[0], n=len(d), h=float(d.h.median()), g=float(g),
                     shift_e_m=float(me), shift_n_m=float(mn), shift_m=float(np.hypot(me, mn)), shift_px=float(np.hypot(me, mn) / g), spread_px=mad, corr_unc_px=mad / np.sqrt(len(d)), agree=agree,
                     drift_px=drift, rot_deg=rot, scale_err=sc, quad_resid_px=qres, z=float(d.z.median()), status="ok" if not fails else "flag", fails=",".join(fails)))
L = pd.DataFrame(rows).sort_values("shift_m", ascending=False)
L.to_csv(sys.argv[2], index=False)
print("segments %d: ok %d, flagged %d" % (len(L), (L.status == "ok").sum(), (L.status == "flag").sum()))
print("why flagged:", pd.Series([f for x in L.fails if x for f in x.split(",")]).value_counts().to_dict())
for nm, sel in (("all", L), ("ok", L[L.status == "ok"])):
    if len(sel):
        print("%-4s shift m: median %.1f p90 %.1f max %.1f | shift px median %.1f p90 %.1f | spread px median %.2f | rot median %.2f deg | scale err median %.3f" % (
            nm, sel.shift_m.median(), sel.shift_m.quantile(.9), sel.shift_m.max(), sel.shift_px.median(), sel.shift_px.quantile(.9), sel.spread_px.median(), sel.rot_deg.median(), sel.scale_err.median()))
print(L.head(15)[["source", "sat", "h", "shift_m", "shift_px", "spread_px", "corr_unc_px", "drift_px", "rot_deg", "scale_err", "agree", "status", "fails"]].to_string(index=False))
