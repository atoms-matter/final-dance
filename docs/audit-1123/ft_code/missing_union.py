"""Frames of FULL_FILE not yet written by ANY of TAGS (original + restart + continuation tags) -> OUT ("set filename" lines). 17 Nov.
  missing_union.py TAG1,TAG2 FULL_FILE OUT"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lustre_safe as LS
R = "/scratch/yashm.iitp/full_v/eval/results/hif_p_"
want = [tuple(l.split()) for l in open(sys.argv[2]) if l.strip()]
have = set()
for t in sys.argv[1].split(","):
    for f in LS.filt(glob.glob(R + t + "/parts/*.jsonl") + glob.glob(R + t + "/*_exact.jsonl")):
        s = os.path.basename(f).split("_exact")[0]
        for l in open(f):
            try:
                have.add((s, json.loads(l)["filename"]))
            except Exception:
                pass
miss = [w for w in want if w not in have]
open(sys.argv[3], "w").write("".join("%s %s\n" % w for w in miss)); LS.report("missing_union"); print(sys.argv[1], "missing", len(miss), "of", len(want))
