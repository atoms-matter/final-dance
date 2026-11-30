"""W1 as a second opinion (16 Nov, after the user found W1's rejection unintuitive): W1 fixed 6 tuav look-alike wrong answers but lost more through
mutual-NN dilution on weak scenes and position. Keep the grid answer (exh3_fit, current matching), and consult the whole-crop run (s4_w1) only
to VETO: if both answer and their positions disagree by more than D sigma, the grid answer is dropped (no answer). Variant 'swap': take the
W1 answer instead. Both replayed under each log's own config; same 1,600 frames; points as the contest bands.
  w1_veto.py"""
import os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP, stage1_loss as SL
from why_train import load, grp
G_, W_ = load("exh3_fit_0,exh3_fit_1,exh3_fit_2"), load("s4_w1")
keys = sorted(set(G_) & set(W_))
rows = []
for k in keys:
    (xg, m), (xw, _) = G_[k], W_[k]
    out = []
    for x in (xg, xw):
        e = x["debug"]["exh"]; d = RP.replay(RP.Frame(x), dict(e["cfg"], lowalt=e.get("lowalt"))); err, p = RP.score(d, m)
        out.append((d, p))
    (dg, pg), (dw, pw) = out
    sg = SL.sigma(float(m["alt"]), float(m["cam_fx"]))
    dis = (RP.haversine(dg["lat"], dg["lon"], dw["lat"], dw["lon"]) / sg) if dg["status"] == "match" and dw["status"] == "match" else None
    rows.append((grp(*k), pg, pw, dis, RP.fold_of(*k)))
G = np.array([r[0] for r in rows]); PG = np.array([r[1] for r in rows]) / 10; PW = np.array([r[2] for r in rows]) / 10
DIS = np.array([np.nan if r[3] is None else r[3] for r in rows])
G3 = np.array(["tuav" if g.startswith("tuav") else g for g in G])
prim = lambda v: np.mean([v[G3 == g].mean() for g in ("tuav", "P4", "HyTES")])
print("frames", len(rows), "| grid", round(prim(PG), 4), "| W1", round(prim(PW), 4), "| both answer and disagree > 8 sigma:", int(np.nansum(DIS > 8)))
for D in (2, 4, 8, 20):
    dis = np.nan_to_num(DIS, nan=0) > D
    veto = np.where(dis, 0.0, PG); swap = np.where(dis, PW, PG)
    print("D %2d sigma: frames %3d | veto %+.4f (wrong %d -> %d) %s | swap %+.4f" % (D, dis.sum(), prim(veto) - prim(PG), (PG < 0).sum(), (veto < 0).sum(),
          " ".join("%s %+.4f" % (g, veto[G == g].mean() - PG[G == g].mean()) for g in sorted(set(G))), prim(swap) - prim(PG)))
F = np.array([r[4] for r in rows])
Ds = (2, 3, 4, 6, 8, 12, 20)
def vet(D):
    return np.where(np.nan_to_num(DIS, nan=0) > D, 0.0, PG)
tuned = PG.copy(); pick = []
for tune, test in (("A", "B"), ("B", "A")):
    best = max(Ds, key=lambda D: prim(np.where(F == tune, vet(D), PG)))
    pick.append(best); tuned[F == test] = vet(best)[F == test]
rng = np.random.default_rng(0); d = tuned - PG
idx = {g: np.nonzero(G3 == g)[0] for g in ("tuav", "P4", "HyTES")}
bs = [np.mean([d[rng.choice(ix, len(ix))].mean() for ix in idx.values()]) for _ in range(2000)]
print("fold-tuned veto: D picked A->B %s, B->A %s | primary %+.4f +- %.4f | wrong %d -> %d | changed frames %d" % (
    pick[0], pick[1], prim(tuned) - prim(PG), 1.96 * np.std(bs), (PG < 0).sum(), (tuned < 0).sum(), (d != 0).sum()))
for f in ("A", "B"):
    s = F == f; print("  fold %s at D 8: %+.4f on %d frames" % (f, np.mean([(vet(8) - PG)[s & (G3 == g)].mean() for g in ("tuav", "P4", "HyTES")]), s.sum()))
