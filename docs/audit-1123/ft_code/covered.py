"""Union coverage check (17 Nov): is every frame of ONLY_FILE written by at least one of TAGS (original + continuation tags)?
  covered.py TAG1,TAG2 ONLY_FILE   -> prints 'yes' or 'no <written>/<total>'"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lustre_safe as LS
R = "/scratch/yashm.iitp/full_v/eval/results/hif_p_"
want = {tuple(l.split()) for l in open(sys.argv[2]) if l.strip()}
have = set()
for t in sys.argv[1].split(","):
    for f in LS.filt(glob.glob(R + t + "/parts/*.jsonl") + glob.glob(R + t + "/*_exact.jsonl")):
        s = os.path.basename(f).split("_exact")[0]
        for l in open(f):
            try:
                have.add((s, json.loads(l)["filename"]))
            except Exception:
                pass
LS.report("covered"); n = len(want & have)
print("yes" if n >= len(want) else "no %d/%d" % (n, len(want)))
