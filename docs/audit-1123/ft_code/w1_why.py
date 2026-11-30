"""Why W1 (whole crop) scores lower than the grid on the same frames: per frame where W1 replays fewer points, the class of the loss."""
import collections, math, os, sys
import numpy as np
sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/ft_code")
import replay as RP
from stage1_loss import classify


def load(tags):
    F = {}
    for t in tags.split(","):
        for f in os.listdir(RP.RES + "hif_p_" + t):
            if f.endswith("_exact.jsonl"):
                s = f[:-12]
                for x in RP.frames(t, s):
                    if (x.get("debug") or {}).get("exh"):
                        F[(s, x["filename"])] = x
    return F


B, W = load("exh3_fit_0,exh3_fit_1,exh3_fit_2"), load("s4_w1")
meta = {}
C = collections.Counter(); lost = collections.defaultdict(float); gained = collections.Counter(); ex = collections.defaultdict(list)
for k in sorted(set(B) & set(W)):
    if k[0] not in meta:
        meta[k[0]] = RP.load_meta(k[0])
    m = meta[k[0]][k[1]]
    r = {}
    for nm, x in (("grid", B[k]), ("whole", W[k])):
        e = x["debug"]["exh"]
        d = RP.replay(RP.Frame(x), dict(e["cfg"], lowalt=e.get("lowalt")))
        err, p = RP.score(d, m)
        c, _, bg, near = classify(x, m, d, err, p, 0.0)
        r[nm] = (p, c, bg, d.get("stage"), sum(len(run["wins"]) for run in e["runs"]))
    g = "tuav" if k[0].startswith("tuav") else "P4" if k[0].startswith("P4") else "HyTES"
    pg, pw = r["grid"][0], r["whole"][0]
    if pw < pg:
        why = r["whole"][1] or "?"
        if why == "never_matched" or why == "coarse_miss":
            why = "lost_correct_window"
        C[(g, why)] += 1; lost[(g, why)] += (pg - pw) / 10
        ex[(g, why)].append((k[1][-30:], pg, pw, r["grid"][2], r["whole"][2]))
    elif pw > pg:
        gained[(g, r["grid"][1] or "?")] += 1
print("frames W1 scores LOWER, by group and W1's loss class (count, points lost /10):")
for k_ in sorted(C):
    print("  %-6s %-20s %3d  %.2f" % (k_[0], k_[1], C[k_], lost[k_]))
print("frames W1 scores HIGHER, by group and the GRID's loss class:", dict(gained))
for k_ in sorted(ex):
    print("examples", k_, ex[k_][:3])
