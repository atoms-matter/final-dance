"""Stage 0 fix: every eval/maps/mt_* map was preprocessed from one template (alt_range 557-1355 m, fine_ref -> MeteorCrater's reference map), so on mt_ sets the fine stage
matched against the WRONG place and sets outside 557-1355 m had no token levels. The mt_ folders are shared (other jobs use them): untouched. For each given set: a new map folder
eval/maps/s0_<map> (same source tif; no fine_ref -> preprocessing builds the set's own fine working copy; alt_range = the set's heights; layout as hif_SwartbergBox7ZA), and a
set copy eval/sets/<set>_s0 (images symlinked, metadata copied from the set given -- the _tc copy where the truth was corrected) whose set.json names the new map.
  stage0_mapfix.py SET ..."""
import json, os, sys
import pandas as pd
B = "/scratch/yashm.iitp/full_v/eval/"
for s in sys.argv[1:]:
    sj = json.load(open(B + "sets/%s/set.json" % s)); old = sj["map"]; c = json.load(open(B + "maps/%s/config.json" % old))
    new = "s0_" + old.replace("mt_", "", 1); md = B + "maps/" + new
    M = pd.read_csv(B + "sets/%s/metadata.csv" % s)
    cfg = {k: c[k] for k in ("maplora", "heads_dir", "boq_ckpt", "mega_ckpt", "s250", "minima_repo") if k in c}
    cfg.update(preprocess=md + "/pre", map=c["map"], fine_over=dict(fine_map_optional=True, map_name=new),
               preprocess_cfg=dict(alt_range=[float(M.alt.min()), float(M.alt.max())], fx_range=[float(M.cam_fx.min()), float(M.cam_fx.max())], map_name=new, workers=8))
    os.makedirs(md, exist_ok=True); json.dump(cfg, open(md + "/config.json", "w"), indent=1)
    so = B + "sets/%s_s0/" % s.replace("_tc", "") if s.endswith("_tc") else B + "sets/%s_s0/" % s
    os.makedirs(so, exist_ok=True)
    if not os.path.exists(so + "images"):
        os.symlink(os.path.realpath(B + "sets/%s/images" % s), so + "images")
    M.to_csv(so + "metadata.csv", index=False)
    sj2 = dict(sj, map=new, map_fix="stage0: own fine working copy + alt range (mt_ template pointed fine at MeteorCrater)", from_set=s); json.dump(sj2, open(so + "set.json", "w"), indent=1)
    print("%-40s -> %-38s map %s alt %.0f-%.0f truth %s" % (s, os.path.basename(so.rstrip("/")), new, M.alt.min(), M.alt.max(), "corrected" if s.endswith("_tc") else "raw (flagged)"))
