"""Frames present in a tag's parts/ but missing from its merged <set>_exact.jsonl files (runs cut before bench2's merge step). 21 Nov.
  merge_gap.py TAG [TAG ...]"""
import glob, json, os, sys
R = "/scratch/yashm.iitp/full_v/eval/results/hif_p_"
def names(fs):
    s = set()
    for f in fs:
        for l in open(f):
            try:
                s.add((os.path.basename(f).split("_exact")[0], json.loads(l)["filename"]))
            except Exception:
                pass
    return s
for t in sys.argv[1:]:
    m = names(glob.glob(R + t + "/*_exact.jsonl")); p = names(glob.glob(R + t + "/parts/*.jsonl"))
    print("%-14s merged %5d parts %5d parts-not-merged %5d" % (t, len(m), len(p), len(p - m)), flush=True)
