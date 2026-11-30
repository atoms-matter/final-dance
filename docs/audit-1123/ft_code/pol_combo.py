"""Both-polarity matching in the pipeline, by replay of two exhaustive logs of the same frames: NORMAL (exh3_fit) and INVERTED query (s6_scr_inv).
Each log replayed under its own config with every bar x f. Combinations (per frame):
  second : the normal answer; if none, the inverted one (= engine cfg second_looks ["qry:inv"], deadline ignored)
  maxinl : both always; the answer with more inliers (ties -> normal)
f chosen on the other dev fold (grid SC); paired bootstrap by group; wrong answers.   pol_combo.py [INV_TAGS]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP
from why_train import load, grp
N_, I_ = load("exh3_fit_0,exh3_fit_1,exh3_fit_2"), load(sys.argv[1] if len(sys.argv) > 1 else "s6_scr_inv")
keys = sorted(set(N_) & set(I_))
SC = [0.9, 1.0, 1.15, 1.3, 1.5]


def rep(x, m, f):
    e = x["debug"]["exh"]; P = dict(e["cfg"], lowalt=e.get("lowalt"))
    for b in ("accept_thr", "fallback_accept_thr", "centre_accept_thr", "early_exit"):
        P[b] = int(round(P[b] * f))
    d = RP.replay(RP.Frame(x), P); return d, RP.score(d, m)[1] / 10


G = np.array([grp(*k) for k in keys]); G3 = np.array(["tuav" if g.startswith("tuav") else g for g in G]); F = np.array([RP.fold_of(*k) for k in keys])
base = np.array([rep(N_[k][0], N_[k][1], 1.0)[1] for k in keys])
prim = lambda v: np.mean([v[G3 == g].mean() for g in ("tuav", "P4", "HyTES")])
R = {}
for f in SC:
    sec, mx = np.zeros(len(keys)), np.zeros(len(keys))
    for i, k in enumerate(keys):
        dn, pn = rep(N_[k][0], N_[k][1], f); di, pi = rep(I_[k][0], I_[k][1], f)
        an, ai = dn["status"] == "match", di["status"] == "match"
        sec[i] = pn if an else (pi if ai else pn)
        mx[i] = pi if (ai and (not an or (di.get("inl") or 0) > (dn.get("inl") or 0))) else pn
    R[f] = {"second": sec, "maxinl": mx}
rng = np.random.default_rng(0)
idx = {g: np.nonzero(G3 == g)[0] for g in ("tuav", "P4", "HyTES")}
ci = lambda d: 1.96 * np.std([np.mean([d[rng.choice(ix, len(ix))].mean() for ix in idx.values()]) for _ in range(1000)])
print("frames", len(keys), "| baseline (normal, f 1) %.4f wrong %d" % (prim(base), (base < 0).sum()))
for name in ("second", "maxinl"):
    for f in SC:
        d = R[f][name] - base
        print("  %-7s f %.2f: %+.4f +- %.4f | %s | wrong %+d" % (name, f, prim(d + base) - prim(base), ci(d), " ".join("%s %+.4f" % (g, d[G == g].mean()) for g in sorted(set(G))), (R[f][name] < 0).sum() - (base < 0).sum()))
    tuned = base.copy(); fs = []
    for tune, test in (("A", "B"), ("B", "A")):
        fb = max(SC, key=lambda f: prim(np.where(F == tune, R[f][name], base))); fs.append(fb); tuned[F == test] = R[fb][name][F == test]
    d = tuned - base
    print("  %-7s FOLD-TUNED (f %s / %s): %+.4f +- %.4f | %s | wrong %+d" % (name, fs[0], fs[1], prim(tuned) - prim(base), ci(d), " ".join("%s %+.4f" % (g, d[G == g].mean()) for g in sorted(set(G))), (tuned < 0).sum() - (base < 0).sum()))
