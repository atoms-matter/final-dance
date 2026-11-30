"""Frames a run was assigned (keys/<set>.<worker>) but never wrote (parts/<set>_exact.<worker>.jsonl): -> ONLY file of \"set filename\" lines.
  missing_keys.py TAG OUT"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lustre_safe as LS
R = "/scratch/yashm.iitp/full_v/eval/results/hif_p_" + sys.argv[1] + "/"
out = []
for k in LS.filt(sorted(glob.glob(R + "keys/*"))):
    s, j = os.path.basename(k).rsplit(".", 1)
    p = R + "parts/%s_exact.%s.jsonl" % (s, j)
    done = {json.loads(l)["filename"] for l in open(p)} if os.path.exists(p) and LS.ok(p) else set()
    out += ["%s %s" % (s, f.strip()) for f in open(k) if f.strip() and f.strip() not in done]
open(sys.argv[2], "w").write("\n".join(out) + "\n"); print("missing", len(out))
