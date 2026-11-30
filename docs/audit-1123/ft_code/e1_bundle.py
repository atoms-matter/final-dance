"""Plan v3 E1: the canvas-fit bundle by replay. Two sets of exhaustive logs of the same frames (current canvas, canvas fit); every bundle =
canvas x early exit (on / off) x pooled RANSAC (off / threshold as a multiple of the accept bar) x verify T (20 / 80), scored at bars x1.30 as logged
(f = 1) and at the bar scale f chosen on the OTHER dev fold. Baseline = current canvas, logged config. Metric (PLAN_V3 section 2): mean of the group
means (tuav, P4, HyTES); paired bootstrap stratified by group; wrong answers; tuav city1 (clean for s250) shown apart.
  e1_bundle.py CUR_TAGS FIT_TAGS"""
import itertools, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP

SC = [float(v) for v in os.environ.get("SC", "0.8,0.9,1.0,1.15,1.3").split(",")]   # bar scales tried (env SC)


def grp(s, fn):
    return ("tuav_city1" if "city1" in fn or "nudt" in fn else "tuav_v5c7") if s.startswith("tuav") else "P4" if s.startswith("P4") else "HyTES"


def load(tags):
    F = {}
    for t in tags.split(","):
        for f in sorted(os.listdir(RP.RES + "hif_p_" + t)):
            if f.endswith("_exact.jsonl"):
                s = f[:-12]; meta = RP.load_meta(s)
                for x in RP.frames(t, s):
                    e = (x.get("debug") or {}).get("exh")
                    if e and not e.get("error"):
                        F[(s, x["filename"])] = (RP.Frame(x), meta[x["filename"]])
    return F


TS = float(os.environ.get("TIME_SCALE", 1.0))
# LOAD_NORM="tuav:0.58,P4:0.69,HyTE:0.66": the canvas-fit logs were timed under heavier GPU load (16 vs 12 workers); per group, the ratio of the
# coarse stage's median time (identical work in both runs) current / fit. Applied to the fit logs' clock only.
LOADN = {kv.split(":")[0][:4]: float(kv.split(":")[1]) for kv in os.environ.get("LOAD_NORM", "").split(",") if kv}     # E3: replay clock x this (Orin gate)


def run(F, keys, ne, pool, vt, f):
    out = np.zeros(len(keys)); wrong = np.zeros(len(keys), bool)
    for i, k in enumerate(keys):
        fr, m = F[k]
        P = dict(fr.e["cfg"], lowalt=fr.e.get("lowalt"))
        for b in ("accept_thr", "fallback_accept_thr", "centre_accept_thr", "early_exit"):
            P[b] = int(round(P[b] * f))
        P["time_scale"] = TS * (LOADN.get(grp(*k)[:4], 1.0) if F is fit else 1.0)     # fit logs: divide out their heavier GPU load (LOAD_NORM)
        if ne:
            P["no_early"] = True
        if pool:
            P["pool"] = int(round(pool * P["accept_thr"]))
        va = list(P["verify_accept"]); va[0] = vt; P["verify_accept"] = va
        p = RP.score(RP.replay(fr, P), m)[1]
        out[i] = p / 10; wrong[i] = p == RP.FAR
    return out, wrong


cur, fit = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(cur) & set(fit))
G = np.array([grp(*k) for k in keys]); fold = np.array([RP.fold_of(*k) for k in keys])
G3 = np.array(["tuav" if g.startswith("tuav") else g for g in G])
print("frames in both logs: %d  " % len(keys) + " ".join("%s %d" % (g, (G == g).sum()) for g in sorted(set(G))))
base, bw = run(cur, keys, False, None, 20, 1.0)
rng = np.random.default_rng(0)


def primary(d):
    return np.mean([d[G3 == g].mean() for g in ("tuav", "P4", "HyTES")])


def ci(d):
    idx = {g: np.nonzero(G3 == g)[0] for g in ("tuav", "P4", "HyTES")}
    bs = [np.mean([d[rng.choice(ix, len(ix))].mean() for ix in idx.values()]) for _ in range(1000)]
    return 1.96 * np.std(bs)


print("baseline (current canvas, logged config): " + " ".join("%s %.4f" % (g, base[G == g].mean()) for g in sorted(set(G))) + "  wrong %d" % bw.sum())
print("%-34s %-22s | %s | wrong | bars re-tuned on the other fold: primary, f(A->B, B->A)" % ("bundle", "primary (f=1)", " ".join("%-10s" % g for g in sorted(set(G)))))
POOLS = [float(v) for v in os.environ.get("POOLS", "1.0,1.5").split(",") if v]
ONLYC = os.environ.get("CANVAS", "cur,fit").split(",")
for canvas, ne, pool, vt in itertools.product(ONLYC, (False, True), [None] + POOLS, (20, 80)):
    F = cur if canvas == "cur" else fit
    if pool and not any(r.get("pool") for r in F[keys[0]][0].e["runs"]):
        continue     # these logs carry no pooled fit
    R = {f: run(F, keys, ne, pool, vt, f) for f in SC}
    d = R[1.0][0] - base
    tuned = base.copy(); fs = []   # audit 17 Nov: frames outside folds A / B keep the baseline (was 0)
    for tune, test in (("A", "B"), ("B", "A")):
        fb = max(SC, key=lambda f: primary(np.where(fold == tune, R[f][0], base) - base))   # score on the tuning fold only (the other fold neutral)
        fs.append(fb); tuned[fold == test] = R[fb][0][fold == test]
    dt = tuned - base
    name = "%s%s%s%s" % (canvas, " +noearly" if ne else "", " +pool%.1f" % pool if pool else "", " +verT80" if vt == 80 else "")
    print("%-34s %+.4f +- %.4f      | %s | %+3d   | %+.4f +- %.4f  f %.2f %.2f" % (
        name, primary(d), ci(d), " ".join("%+.4f   " % d[G == g].mean() for g in sorted(set(G))), R[1.0][1].sum() - bw.sum(), primary(dt), ci(dt), fs[0], fs[1]), flush=True)
    if os.environ.get("PER_F"):     # every bar scale at a FIXED f on both folds (e.g. the f an impostor run requires), not only the fold-tuned one
        for f in SC:
            df = R[f][0] - base
            print("      at fixed f %.2f: primary %+.4f +- %.4f | %s | wrong %+d" % (f, primary(df), ci(df), " ".join("%+.4f" % df[G == g].mean() for g in sorted(set(G))), R[f][1].sum() - bw.sum()), flush=True)
