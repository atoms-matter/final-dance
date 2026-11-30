"""Stage 4: relational accept model on the exhaustive logs (CPU). The chain's answer (replayed at bar scale f) is kept only if a small logistic model
says it is likely right; a vetoed frame falls back to the coarse decision, as the pipeline does when fine has no answer.
Features of the answer, all from the logs (no truth): log inliers / bar; best rival = max inliers of valid windows (any candidate, any stage) placed
> 4 sigma from the answer, as a ratio to the answer's inliers; number of OTHER candidates (independent crops) whose best valid window agrees within
2 sigma; agreeing windows of the answer's own crop; |log homography scale|; the gsd retry agreeing (0/1); stage flags; log altitude.
Label: answer within 8 sigma (not a -20). Fitted on dev-A answers, veto threshold tau (and bar scale f) chosen on dev-A by score, scored on dev-B;
then swapped. Baseline = the logged config without the model, same frames.
  stage4_accept.py TAG[,TAG]"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP


class LogisticRegression:
    """L2-regularised logistic regression (Newton steps) on standardised features; the scikit-learn API used below (fit, predict_proba, coef_)."""
    def __init__(self, C=1.0, max_iter=50):
        self.C, self.it = C, max_iter

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd]); w = np.zeros(Z.shape[1])
        R = np.eye(len(w)) / self.C; R[0, 0] = 0
        for _ in range(self.it):
            p = 1 / (1 + np.exp(-Z @ w))
            g = Z.T @ (p - y) + R @ w
            Hm = (Z * (p * (1 - p))[:, None]).T @ Z + R
            step = np.linalg.solve(Hm, g); w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w = w; self.coef_ = np.array([w[1:]])
        return self

    def predict_proba(self, X):
        Z = (np.asarray(X, float) - self.mu) / self.sd
        p = 1 / (1 + np.exp(-(self.w[0] + Z @ self.w[1:])))
        return np.stack([1 - p, p], 1)

tags = sys.argv[1].split(",")
FEAT3 = "--feat3" in sys.argv
VT = 80 if "--vert80" in sys.argv else None
TOP5_FULL = "--top5-full" in sys.argv or "--final" in sys.argv
NOEARLY_ALL = "--noearly-all" in sys.argv     # the confirmation config: early_exit 0 in every stage (features then see every window run)
NOEARLY5 = "--final" in sys.argv     # deployable form: the top-5 candidates are matched without early exit (answer = best window), features from them
ONLY_SEEN = "--all-windows" not in sys.argv     # default: only windows the timed chain has run when it answers (deployable); --all-windows: the exhaustive view
F = []
for t in tags:
    for f in sorted(os.listdir(RP.RES + "hif_p_" + t)):
        if f.endswith("_exact.jsonl"):
            s = f[:-12]; meta = RP.load_meta(s)
            for x in RP.frames(t, s):
                ex = (x.get("debug") or {}).get("exh")
                if ex and not ex.get("error"):
                    m = meta[x["filename"]]
                    F.append((s, RP.fold_of(s, x["filename"]), RP.Frame(x), m, math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))))


def hscale(row):
    if len(row) < 7 or row[6] is None:
        return 0.0
    H = np.asarray(row[6]).reshape(3, 3)
    d = abs(np.linalg.det(H[:2, :2]))
    return abs(math.log(math.sqrt(d))) if d > 0 else 3.0


def feats(fr, d, sig, P):
    e = fr.e; lat, lon = d["lat"], d["lon"]; inl = max(d["inl"], 1)
    rival, agree_c, own, regsd_ok, hs = 0, 0, 0, 0, 0.0
    seen = {(g, po, rk): nw for g, po, rk, nw in d.get("visited", [])} if ONLY_SEEN else None
    if TOP5_FULL and seen is not None:     # deployable extension: the top-k crops (always matched) scanned to the end, no early exit
        for r in e["runs"]:
            if r["policy"] == "grid" and r["gsd"] == 1.0 and r["rank"] <= P["topk"]:
                seen[(1.0, "grid", r["rank"])] = len(r["wins"])
    for r in e["runs"]:
        key = (r["gsd"], r["policy"], r["rank"])
        if seen is not None and key not in seen:
            continue
        bestv, bestrow = None, None
        for w in (r["wins"][:seen[key]] if seen is not None else r["wins"]):
            if not w[2] or w[3] is None:
                continue
            dist = RP.haversine(w[3], w[4], lat, lon)
            if dist > 4 * sig:
                rival = max(rival, w[1])
            if bestv is None or w[1] > bestv:
                bestv, bestrow = w[1], w
            if r["rank"] == d["rank"] and r["policy"] == "grid" and r["gsd"] == 1.0 and dist <= 2 * sig:
                own += 1
                if w[1] == d["inl"]:
                    hs = hscale(w)
        if bestrow is not None and RP.haversine(bestrow[3], bestrow[4], lat, lon) <= 2 * sig:
            if r["rank"] != d["rank"] and r["policy"] == "grid" and r["gsd"] == 1.0:
                agree_c += 1
            if r["gsd"] != 1.0:
                regsd_ok = 1
    bar = P["accept_thr"] if d["stage"] in ("top5", "regsd", "two_pass") else P["fallback_accept_thr"]
    st = d["stage"]
    if FEAT3:     # the small model: inliers / bar, rival ratio, agreeing windows in the answer's crop
        return [math.log(inl / bar), rival / inl, math.log1p(own)]
    return [math.log(inl / bar), rival / inl, math.log1p(agree_c), math.log1p(own), hs, regsd_ok, float(st == "fallback"), float(st == "centre"),
            float(st in ("verify", "two_pass")), math.log(max(float(fr.x["alt"]), 50.0))]


def build(f):
    rows = []
    for s, fold, fr, m, sig in F:
        P = dict(fr.e["cfg"], lowalt=fr.e.get("lowalt"), no_early_top5=NOEARLY5, no_early=NOEARLY_ALL)
        for k in ("accept_thr", "fallback_accept_thr", "centre_accept_thr", "early_exit"):
            P[k] = int(round(P[k] * f))
        if VT:
            va = list(P["verify_accept"]); va[0] = VT; P["verify_accept"] = va
        d = RP.replay(fr, P)
        err, p = RP.score(d, m)
        cd = fr.e.get("coarse_dec") or {}
        _, pc = RP.score(dict(status=cd.get("status"), lat=cd.get("lat"), lon=cd.get("lon")), m)
        if d.get("why") == "fine":
            rows.append((fold, s, p, pc, feats(fr, d, sig, P), p != RP.FAR, "city1" in fr.x["filename"] or "nudt" in fr.x["filename"]))
        else:
            rows.append((fold, s, p, pc, None, None, "city1" in fr.x["filename"] or "nudt" in fr.x["filename"]))
    return rows


def probs(mdl, rows):
    """P(answer right) per frame; 1.0 for frames without a fine answer (nothing to veto)."""
    idx = [i for i, r in enumerate(rows) if r[4] is not None]
    out = np.ones(len(rows))
    if idx:
        out[idx] = mdl.predict_proba(np.array([rows[i][4] for i in idx]))[:, 1]
    return out


base = build(1.0)
if "--final" in sys.argv:
    # the shipped form: bars unchanged (f = 1), model fitted on ALL dev answers; tau = the value that maximises the OUT-OF-FOLD score
    # (model fitted on A scores B, fitted on B scores A), so tau is never chosen on frames its model was fitted on
    rows = base; oof = np.ones(len(rows))
    for tr, te in (("A", "B"), ("B", "A")):
        T = [r for r in rows if r[0] == tr and r[4] is not None]
        mdl = LogisticRegression(C=1.0).fit([r[4] for r in T], [r[5] for r in T])
        idx = [i for i, r in enumerate(rows) if r[0] == te]
        oof[idx] = probs(mdl, [rows[i] for i in idx])
    sc = {round(t, 2): np.mean([(r[2] if q >= t else r[3]) / 10 for r, q in zip(rows, oof)]) for t in np.linspace(0, 0.95, 20)}
    tau = max(sc, key=sc.get)
    print("out-of-fold score by tau:", {k: round(v, 4) for k, v in sc.items()})
    print("tau %.2f  OOF score %.4f vs no model %.4f; wrong %d -> %d" % (tau, sc[tau], sc[0.0], sum(r[2] == RP.FAR for r in rows),
                                                                          sum(r[2] == RP.FAR and q >= tau for r, q in zip(rows, oof))))
    gg = np.array(["tuav_city1" if (r[1].startswith("tuav") and r[6]) else "tuav_v5c7" if r[1].startswith("tuav") else "P4" if r[1].startswith("P4") else "HyTES" for r in rows])
    dv = np.array([((r[2] if q >= tau else r[3]) - r[2]) / 10 for r, q in zip(rows, oof)])
    rg = np.random.default_rng(0)
    print("veto effect out-of-fold (vs the same config without the model): " + "  ".join("%s %+.4f" % (g, dv[gg == g].mean()) for g in sorted(set(gg))) +
          "  | all %+.4f +- %.4f | answers vetoed %d: wrong %d, +10 %d" % (dv.mean(), 1.96 * np.std([dv[rg.integers(0, len(dv), len(dv))].mean() for _ in range(1000)]),
          sum(q < tau for q in oof), sum(q < tau and r[2] == RP.FAR for r, q in zip(rows, oof)), sum(q < tau and r[2] == 10 for r, q in zip(rows, oof))))
    pr_ok = [q for r, q in zip(rows, oof) if r[4] is not None and r[2] != RP.FAR]; pr_w = [q for r, q in zip(rows, oof) if r[4] is not None and r[2] == RP.FAR]
    print("scale check, out-of-fold P(right): right answers p1 %.2f p5 %.2f median %.2f | wrong answers %s" % (*np.percentile(pr_ok, [1, 5, 50]), np.round(sorted(pr_w), 2).tolist()))
    T = [r for r in rows if r[4] is not None]
    mdl = LogisticRegression(C=1.0).fit([r[4] for r in T], [r[5] for r in T])
    names = ["log_inl_bar", "rival_ratio", "log1p_own_wins"] if FEAT3 else ["log_inl_bar", "rival_ratio", "log1p_agree_cands", "log1p_own_wins", "abs_log_hscale", "regsd_agree", "st_fallback", "st_centre", "st_verify_2pass", "log_alt"]
    json.dump(dict(features=names, mu=mdl.mu.tolist(), sd=mdl.sd.tolist(), w=mdl.w.tolist(), tau=float(tau), n=len(T), wrong=int(sum(1 - r[5] for r in T)),
                   note="stage 4 relational veto, fitted on all dev answers (s250 bf x1.30, %s); tau out-of-fold" % ("early_exit 0 everywhere" if NOEARLY_ALL else "top-5 without early exit")),
              open(os.environ.get("AM_OUT") or "/scratch/yashm.iitp/hif_fine_v1/stage1/accept_model%s.json" % ("_ne" if NOEARLY_ALL else ""), "w"), indent=1)
    print("weights", dict(zip(names, np.round(mdl.coef_[0], 2))))
    sys.exit(0)
rng = np.random.default_rng(0)
grid_f = [0.6, 0.7, 0.8, 0.9, 1.0]
R = {f: build(f) for f in grid_f}
print("frames", len(F))
for tune, test in (("A", "B"), ("B", "A")):
    best = None
    for f in grid_f:
        tr = [r for r in R[f] if r[0] == tune and r[4] is not None]
        X = np.array([r[4] for r in tr]); y = np.array([r[5] for r in tr])
        if y.all() or not y.any():
            continue
        mdl = LogisticRegression(C=1.0).fit(X, y)
        rows = [r for r in R[f] if r[0] == tune]
        pr = probs(mdl, rows)
        for tau in np.linspace(0.0, 0.9, 19):
            sc = np.mean([(r[2] if q >= tau else r[3]) / 10 for r, q in zip(rows, pr)])
            if best is None or sc > best[0]:
                best = (sc, f, tau, mdl)
    sc, f, tau, mdl = best
    rows = [r for r in R[f] if r[0] == test]; pr = probs(mdl, rows)
    v = np.array([(r[2] if q >= tau else r[3]) / 10 for r, q in zip(rows, pr)])
    b = np.array([r[2] / 10 for r in base if r[0] == test])
    sets = [r[1] for r in base if r[0] == test]
    dlt = v - b
    ci = 1.96 * np.std([dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(2000)])
    wv = sum(1 for r, q in zip(rows, pr) if r[2] == RP.FAR and q >= tau)
    wb = sum(1 for r in base if r[0] == test and r[2] == RP.FAR)
    print("tuned on %s (f=%.2f tau=%.2f, A-score %.4f) -> %s: %+.4f +- %.4f  wrong %d -> %d" % (tune, f, tau, sc, test, dlt.mean(), ci, wb, wv))
    for g in ("tuav", "P4", "HyTES"):
        sel = np.array([(s.startswith(g) if g != "HyTES" else not s.startswith(("tuav", "P4"))) for s in sets])
        if sel.any():
            print("    %-6s n %4d  %+.4f" % (g, sel.sum(), dlt[sel].mean()))
    print("    weights", dict(zip(["log_inl/bar", "rival/inl", "log1p_agree_cands", "log1p_own_wins", "|log hscale|", "regsd_agree", "fallback", "centre", "verify/2pass", "log_alt"],
                                np.round(mdl.coef_[0], 2))))
