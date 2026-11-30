"""Pipeline batch table: per tag (hif_p_*), accuracy = mean contest points / 10 per frame, (wrong answers), per group; mean seconds per frame.  pipe_report.py [tag ...]"""
import glob, json, os, sys
import numpy as np
B = "/scratch/yashm.iitp/full_v/eval/results/"
G = {"d1 truth": ["hif_d1truth"], "d1 5km": ["d1raw"], "HyTES held-out": ["20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater", "20150428t191950_ControlledRelease",
     "20231109t121336_AgulhasBox5ZA", "20231109t121532_AgulhasBox5ZA"], "YoloCA+Canyon": ["20190501t210017_YoloCA", "20140703t172752_CanyonLands"], "tuav_test": ["tuav_test"], "P4": ["P4_test300"]}
tags = sys.argv[1:] or sorted(os.path.basename(d) for d in glob.glob(B + "hif_p_*"))
print("%-18s" % "config" + "".join("%-20s" % g for g in G) + " s/frame")
for t in tags:
    line = "%-18s" % t.replace("hif_p_", ""); secs = []
    for g, ss in G.items():
        X = [x for s in ss for f in glob.glob(B + "%s/%s_%s.jsonl" % (t, s, os.environ.get("MODE", "exact"))) for x in map(json.loads, open(f))]
        if not X:
            line += "%-20s" % "-"; continue
        p = np.array([x.get("points", 0) for x in X], float); w = sum(1 for x in X if x.get("points", 0) == -20)
        secs += [x.get("seconds", 0) for x in X]
        line += "%-20s" % ("%.3f (%d) n%d" % (p.mean() / 10, w, len(X)))
    print(line + " %.2f" % (np.mean(secs) if secs else float("nan")))
