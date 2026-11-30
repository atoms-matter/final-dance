"""Stage 1.4 proxy check: does the dev-PAIR score rank checkpoints the way the dev PIPELINE does? 13 checkpoints with both (pipeline at bars x1.30).
Spearman rho with a bootstrap over checkpoints (5000 draws); the pipeline side also given with its own noise (frame bootstrap SD of each model's mean).
  stage1_proxy.py"""
import json, os
import numpy as np
from scipy.stats import spearmanr
_src = open("/scratch/yashm.iitp/hif_fine_v1/ft_code/stage2_report.py").read()
exec(_src[_src.index("def pts("):_src.index("M = {")])  # pts() and table() of the Stage 2 report, unchanged
import pandas as pd
F = pd.read_csv("/scratch/yashm.iitp/hif_fine_v1/stage0/frames_split_labels.csv.gz", low_memory=False, usecols=["cluster", "dev_fold", "split"])
FOLD = F[F.split == "dev"].drop_duplicates("cluster").set_index("cluster").dev_fold.to_dict()
R = "/scratch/yashm.iitp/full_v/eval/results/"; S2 = "/scratch/yashm.iitp/hif_fine_v1/stage2/"
MAP = {"sv_s250bf_x130": "s250_bf", "dv_N6bf_x130": "N6s250_bf", "dv_N8bf_x130": "N8s250_bf", "dv_N12bf_x130": "N12s250_bf", "dv_N13bf_x130": "N13s250_bf",
       "dv_N17bf_x130": "N17s250_bf", "dv_N68bf_x130": "soupN68s250_bf", "dv_N6814bf_x130": "soupN6814_bf", "dv_N1315bf_x130": "soupN1315_bf",
       "dv_N1216bf_x130": "soupN1216_bf", "dv_N7soupbf_x130": "soupN7_bf", "dv_N79soupbf_x130": "soupN79_bf", "dv_L23x6bf_x130": "soupL23x6_bf"}
rows = []
for tag, pf in MAP.items():
    X, P, T = table(json.load(open(S2 + "cmp_%s.json" % pf))["dev"], "homog")
    g = {"hytes": [], "real": []}
    for f in os.listdir(R + "hif_p_" + tag):
        if f.endswith("_exact.jsonl"):
            v = [(json.loads(l).get("points") or 0) / 10 for l in open(R + "hif_p_" + tag + "/" + f)]
            g["real" if f.startswith(("tuav", "P4")) else "hytes"] += v
    rows.append((tag, P.p.mean(), np.mean(g["hytes"]), np.mean(g["real"]), np.mean(g["hytes"] + g["real"])))
    print("%-22s pair %.3f | pipeline HyTES %.4f real %.4f all %.4f" % rows[-1])
A = np.array([r[1:] for r in rows]); rng = np.random.default_rng(0)
for j, name in ((1, "HyTES"), (2, "real (tuav+P4)"), (3, "all")):
    rho = spearmanr(A[:, 0], A[:, j])[0]
    bs = [spearmanr(A[i, 0], A[i, j])[0] for i in [rng.integers(0, len(A), len(A)) for _ in range(5000)]]
    bs = np.array([b for b in bs if np.isfinite(b)])
    print("pair score vs pipeline %-15s Spearman %+.2f  95%% CI [%+.2f, %+.2f]  spread: pair %.2f pts, pipeline %.4f" % (name, rho, *np.percentile(bs, [2.5, 97.5]), np.ptp(A[:, 0]), np.ptp(A[:, j])))
