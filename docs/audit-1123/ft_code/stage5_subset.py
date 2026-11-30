"""Stage 5 screening subset: ~800 dev frames, stratified (tuav 300, P4 100, HyTES >= 1500 m 200, other HyTES 200; fixed seed). Validated on the 13
checkpoints that have full-dev pipeline runs at bars x1.30: Spearman between subset score and full-dev score (bootstrap over checkpoints), overall and
per group. Written to stage5/screen_subset.txt ("set filename" lines, the bench ONLY format) if used.
  stage5_subset.py [MULT]"""
import json, os, random
import numpy as np
from scipy.stats import spearmanr
R = "/scratch/yashm.iitp/full_v/eval/results/"
TAGS = ["sv_s250bf_x130", "dv_N6bf_x130", "dv_N8bf_x130", "dv_N12bf_x130", "dv_N13bf_x130", "dv_N17bf_x130", "dv_N68bf_x130", "dv_N6814bf_x130",
        "dv_N1315bf_x130", "dv_N1216bf_x130", "dv_N7soupbf_x130", "dv_N79soupbf_x130", "dv_L23x6bf_x130"]
P = {}
for t in TAGS:
    for f in os.listdir(R + "hif_p_" + t):
        if f.endswith("_exact.jsonl"):
            for l in open(R + "hif_p_%s/%s" % (t, f)):
                x = json.loads(l); P.setdefault((f[:-12], x["filename"]), {})[t] = (x.get("points") or 0) / 10, x["alt"]
keys = sorted(k for k, v in P.items() if len(v) == len(TAGS))
grp = lambda k: "tuav" if k[0].startswith("tuav") else "P4" if k[0].startswith("P4") else ("hi" if P[k][TAGS[0]][1] >= 1500 else "lo")
import sys
mult = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0     # subset size x mult (1 = 800 frames)
rng = random.Random(0); want = {g: int(n * mult) for g, n in dict(tuav=300, P4=100, hi=200, lo=200).items()}; sub = []
for g, n in want.items():
    ks = [k for k in keys if grp(k) == g]; sub += rng.sample(ks, min(n, len(ks)))
full = np.array([np.mean([P[k][t][0] for k in keys]) for t in TAGS]); subs = np.array([np.mean([P[k][t][0] for k in sub]) for t in TAGS])
r0 = spearmanr(full, subs)[0]; nr = np.random.default_rng(0)
bs = [spearmanr(full[i], subs[i])[0] for i in [nr.integers(0, len(TAGS), len(TAGS)) for _ in range(2000)]]
print("subset %d frames of %d; Spearman subset vs full-dev score over %d checkpoints: %.2f  95%% CI [%.2f, %.2f]" % (len(sub), len(keys), len(TAGS), r0, *np.nanpercentile(bs, [2.5, 97.5])))
for g in ("tuav", "P4", "hi", "lo"):
    fk = [k for k in keys if grp(k) == g]; sk = [k for k in sub if grp(k) == g]
    f_ = [np.mean([P[k][t][0] for k in fk]) for t in TAGS]; s_ = [np.mean([P[k][t][0] for k in sk]) for t in TAGS]
    print("  %-5s full n %4d subset n %3d  Spearman %.2f  spread full %.4f" % (g, len(fk), len(sk), spearmanr(f_, s_)[0], np.ptp(f_)))
for t, a, b in zip(TAGS, full, subs):
    print("  %-20s full %.4f subset %.4f" % (t, a, b))
os.makedirs("/scratch/yashm.iitp/hif_fine_v1/stage5", exist_ok=True)
open("/scratch/yashm.iitp/hif_fine_v1/stage5/screen_subset_x%g.txt" % mult, "w").write("".join("%s %s\n" % k for k in sub))
