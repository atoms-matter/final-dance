"""Stage 3 replay experiments (CPU, exhaustive logs). For each variant the bar scale f (accept, fallback, centre, early exit, all x f) is chosen on dev-A
by score and scored on dev-B, and the other way round; reported against the baseline (the logged config) on the same frames.
  stage3_replay.py TAG[,TAG] [--variants base,noearly,agree1,agree2,pool...]"""
import argparse, json, math, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP

ap = argparse.ArgumentParser(); ap.add_argument("tags"); ap.add_argument("--variants", default="base,noearly,agree0.5,agree1,agree2")
ap.add_argument("--scales", default="0.7,0.8,0.9,1.0,1.1,1.2,1.35,1.5,1.75,2.0,2.5,3.0")
a = ap.parse_args()
tags = a.tags.split(","); scales = [float(x) for x in a.scales.split(",")]
F = []
for t in tags:
    for f in sorted(os.listdir(RP.RES + "hif_p_" + t)):
        if not f.endswith("_exact.jsonl"):
            continue
        s = f[:-12]; meta = RP.load_meta(s)
        for x in RP.frames(t, s):
            ex = (x.get("debug") or {}).get("exh")
            if ex and not ex.get("error"):
                m = meta[x["filename"]]
                F.append((s, RP.fold_of(s, x["filename"]), RP.Frame(x), m, math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))))
print("frames", len(F), "A", sum(f[1] == "A" for f in F), "B", sum(f[1] == "B" for f in F))


def run(var, f):
    out = []
    for s, fold, fr, m, sig in F:
        P = dict(fr.e["cfg"], lowalt=fr.e.get("lowalt"), _sig=sig)
        for k in ("accept_thr", "fallback_accept_thr", "centre_accept_thr", "early_exit"):
            if P.get(k):
                P[k] = int(round(P[k] * f))
        if var == "noearly":
            P["no_early"] = True
        elif var.startswith("agree"):
            P["agree_sig"] = float(var[5:])
        elif var.startswith("recentre"):
            P["recentre"] = float(var[8:] or 1.0)
        elif var.startswith("median"):
            P["pos_median"] = int(var[6:] or 30)
        elif var.startswith("nemed"):     # early exit off + median position
            P["no_early"] = True; P["pos_median"] = int(var[5:] or 30)
        elif var.startswith("pool"):
            P["pool"] = int(round(float(var[4:]) * P["accept_thr"]))  # pool threshold as a multiple of the (scaled) accept bar
        d = RP.replay(fr, P)
        err, p = RP.score(d, m)
        out.append((fold, p / 10, p == RP.FAR, s))
    return out


base = run("base", 1.0)
bA = np.array([o[1] for o in base]); fold = np.array([o[0] for o in base])
rng = np.random.default_rng(0)
print("%-10s %-30s %-30s" % ("variant", "tuned on A -> scored on B", "tuned on B -> scored on A"))
for var in a.variants.split(","):
    R = {f: run(var, f) for f in (scales if var != "base" else [1.0])}
    line = "%-10s" % var
    for tune, test in (("A", "B"), ("B", "A")):
        sc = {f: np.mean([o[1] for o in R[f] if o[0] == tune]) for f in R}
        fb = max(sc, key=sc.get)
        v = np.array([o[1] for o in R[fb]]); sel = fold == test
        d = v[sel] - bA[sel]
        ci = 1.96 * np.std([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)])
        wr = sum(o[2] for o in R[fb] if o[0] == test) - sum(o[2] for o in base if o[0] == test)
        line += "  f=%.2f %+.4f±%.4f wrong%+d" % (fb, d.mean(), ci, wr)
    print(line, flush=True)
print("baseline score A %.4f B %.4f" % (bA[fold == "A"].mean(), bA[fold == "B"].mean()))
