"""Expected-points abstention model.

For every candidate answer (each fine candidate that passed the geometry checks, plus the coarse stage's first spot) the model gives
P(error <= k sigma) for k = 1, 2, 4, 8, and from those the answer's expected contest points:

    EV = 10 P1 + 6 (P2 - P1) + 3 (P4 - P2) + 0 (P8 - P4) - 20 (1 - P8)

The layer answers with the candidate of highest EV when that EV is above a margin lambda (per altitude band), else says "no match".
Answering pays when P(wrong) < g / (g + 20), g being what a right answer earns: about 0.3 for a fine match, 0.13 for a +3 answer.

Model: one L2 logistic regression per k on standardised features (abstain.features.cand_vector), then a Platt rescaling fitted on
out-of-fold scores, then a monotone repair (P1 <= P2 <= P4 <= P8). The Platt rescaling has altitude terms (slope and offset linear in
log altitude, shrunk toward one shared Platt), so thin altitude bands borrow from the others instead of getting their own noisy fit
(platt="band", one Platt per band, is kept for comparison). The answer is the best of many candidates, and the best of many noisy
estimates is optimistic, so the chosen candidate's P1 and P8 go through one more isotonic map fitted on the out-of-fold chosen
candidates (EVModel.recal). Feature choice guards against what sank an earlier
learned gate on this project (fitted on one set, 7 wrong answers on held-out data): a feature is kept only if its coefficient has the
expected sign in every leave-one-group-out fold. Two models: "base" (no verify z) and "vz" (base + verify z, trained on the candidates that
have it). Inference is a few dot products from a JSON file, so the Jetson needs nothing new; fitting is numpy too.
"""
import json
import math

import numpy as np

from abstain import features as AF

KS = (1, 2, 4, 8)
POINTS = (10, 6, 3, 0)
WRONG = -20
BANDS = (0, 150, 300, 600, 1200, 1e9)
# feature -> expected sign of its effect on "the answer is right" (+1 / -1), 0 = no prior (kept if it is stable in sign across folds)
SIGNS = dict(li=1, ratio=1, conf=1, nfa=1, rival=-1, rcrop=-1, wagree=1, nagree=1, spread=1, elong=1, jack=-1, zf=1, vmargin=1, fam=1,
             lrank=-1, move=-1, late=-1, retry=0, lalt=0, coarse=0, coarse_lalt=0, hyp=-1,
             res90=-1, magsac=1, istwo=0, tpgain=0, tpshift=-1, lcontrast=0, qvalid=0,
             ztok=1, ztok_c=1, zedge=1, agree_tf=1, zrep=1, s86=0, z86=1)
VZ_SIGNS = dict(vz=1, vz_gap=1)


def band_of(alt):
    return int(np.searchsorted(BANDS, float(alt), side="right") - 1)


def ev_of(P):
    p1, p2, p4, p8 = P
    return 10 * p1 + 6 * (p2 - p1) + 3 * (p4 - p2) + WRONG * (1 - p8)


def points(err, sig):
    if err is None:
        return 0
    for k, pt in zip(KS, POINTS):
        if err <= k * sig:
            return pt
    return WRONG


def lalt_of(alt):
    return math.log(max(float(alt), 50.0) / 300.0)


def candidates(rec, ctx=None, coarse=True):
    """(candidates of one record, their indices in fine.cands; -1 = the coarse source spot, -2 = the token search's spot if elsewhere)."""
    ctx = ctx or AF.context(rec)
    cands = (rec.get("fine") or {}).get("cands") or []
    out = [(c, i) for i, c in enumerate(cands) if c.get("ok") and c.get("pos") is not None]
    if coarse:
        out += [(cc, -1 - k) for k, cc in enumerate(AF.coarse_cands(ctx))]
    return out


def label(c, rec):
    """Error of a candidate in sigma (records hold offsets from the truth). A negative record's truth is outside the circle: always wrong."""
    if rec.get("negative") or (rec.get("fine") or {}).get("impostor"):
        return 1e9
    return math.hypot(*c["pos"]) / (rec.get("sig") or 10.0)


def table(recs, early_exit=60, coarse=True, group_key="site", label_shift=0.0, draws=4, seed=42):
    """Rows for fitting: X dicts, error in sigma, frame index, candidate index, group, altitude, weight (each frame sums to 1).
    label_shift R (m): the map has no GCPs, so the final map's offset is unknown. Each candidate's label is then the error of pos + delta
    for `draws` offsets delta drawn uniformly in a disc of radius R (weight 1 / draws each): P1 / P2 learn to be cautious about a few
    metres of map offset; P8 barely moves. Negatives are wrong whatever the offset. Deterministic for a given input order."""
    rows, rng = [], np.random.default_rng(seed)
    for fi, r in enumerate(recs):
        ctx = AF.context(r, early_exit)
        cs = candidates(r, ctx, coarse)
        all_c = r["fine"]["cands"]
        for c, i in cs:
            base = dict(x=AF.cand_vector(c, all_c, ctx), f=fi, i=i, g=str(r.get(group_key) or r.get("line") or "?"), alt=float(r.get("alt") or 300.0))
            if label_shift and label(c, r) < 1e8:
                rad, th = label_shift * np.sqrt(rng.random(draws)), 2 * np.pi * rng.random(draws)
                sig = r.get("sig") or 10.0
                for dx, dy in zip(rad * np.cos(th), rad * np.sin(th)):
                    rows.append(dict(base, e=math.hypot(c["pos"][0] + dx, c["pos"][1] + dy) / sig, w=1.0 / (len(cs) * draws)))
            else:
                rows.append(dict(base, e=label(c, r), w=1.0 / len(cs)))
    return rows


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class LinearK:
    """Four logistic regressions sharing one feature list, plus Platt: "alt,j" -> (a0, a1, b0, b1), slope a0 + a1 lalt and offset b0 + b1 lalt;
    or the older "band,j" -> (a, b) per altitude band. Pure numpy at prediction time."""

    def __init__(self, feats, mu, sd, coef, icpt, platt):
        self.feats, self.mu, self.sd, self.coef, self.icpt, self.platt = feats, np.asarray(mu), np.asarray(sd), np.asarray(coef), np.asarray(icpt), platt

    def raw(self, xs):
        X = (np.array([[x.get(f, 0.0) for f in self.feats] for x in xs], np.float64) - self.mu) / self.sd
        return X @ self.coef.T + self.icpt                      # (n, 4) logits

    def predict(self, xs, alts):
        Z = self.raw(xs)
        P = np.empty_like(Z)
        for n, alt in enumerate(alts):
            for j in range(len(KS)):
                P[n, j] = _sigmoid(_platt(self.platt, j, alt, Z[n, j]))
        return np.maximum.accumulate(P, axis=1)                  # P1 <= P2 <= P4 <= P8

    def to_dict(self):
        return dict(feats=self.feats, mu=self.mu.tolist(), sd=self.sd.tolist(), coef=self.coef.tolist(), icpt=self.icpt.tolist(), platt=self.platt)

    @classmethod
    def from_dict(cls, d):
        return cls(d["feats"], d["mu"], d["sd"], d["coef"], d["icpt"], {k: tuple(v) for k, v in d["platt"].items()})


def _platt(platt, j, alt, z):
    if f"alt,{j}" in platt:
        a0, a1, b0, b1 = platt[f"alt,{j}"]
        la = lalt_of(alt)
        return max(a0 + a1 * la, 1e-3) * z + b0 + b1 * la      # the slope stays positive: Platt must keep the order of the scores
    a, b = platt.get(f"{band_of(alt)},{j}", platt.get(f"all,{j}", (1.0, 0.0)))
    return a * z + b


def _fit_lr(X, y, w, C, iters=50, reg=None):
    """Weighted logistic regression with an L2 penalty 1/(2C) |coef|^2 (intercept not penalised), by Newton steps: same objective as
    scikit-learn's LogisticRegression(C) with sample weights, no dependency (the PARAM env has no scikit-learn).
    reg: per-coefficient penalties instead of 1/C (the intercept is never penalised)."""
    X, y, w = np.asarray(X, np.float64), np.asarray(y, np.float64), np.asarray(w, np.float64)
    if len(set(y.tolist())) < 2:
        return np.zeros(X.shape[1]), float(_logit(np.array([y.mean()]))[0])
    A = np.hstack([X, np.ones((len(X), 1))])
    beta = np.zeros(A.shape[1])
    reg = np.append(np.asarray(reg, np.float64), 0.0) if reg is not None else np.full(A.shape[1], 1.0 / C)
    reg[-1] = 0.0
    for _ in range(iters):
        p = _sigmoid(A @ beta)
        g = A.T @ (w * (p - y)) + reg * beta
        Hs = (A * (w * p * (1 - p))[:, None]).T @ A + np.diag(reg + 1e-9)
        step = np.linalg.solve(Hs, g)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta[:-1], float(beta[-1])


def _folds(groups, n_max=8):
    gs = sorted(set(groups))
    if len(gs) < 2:
        return []
    k = min(n_max, len(gs))
    return [[g for j, g in enumerate(gs) if j % k == i] for i in range(k)]


def fit_platt_alt(z, la, y, w, shrink=20.0):
    """Platt with altitude terms on out-of-fold logits z: sigmoid((a0 + a1 la) z + b0 + b1 la). a1 and b1 are shrunk toward 0 (one shared
    Platt) with an L2 penalty `shrink`, so an altitude effect needs data behind it. -> (a0, a1, b0, b1), or None if it cannot be fitted."""
    if len(z) < 40 or not 0 < np.average(y, weights=w) < 1:
        return None
    X = np.column_stack([z, z * la, la])
    cf, b0 = _fit_lr(X, y, w, 1.0, reg=[1e-6, shrink, shrink])
    if cf[0] <= 0:
        return None
    return float(cf[0]), float(cf[1]), float(b0), float(cf[2])


def fit_linear(rows, signs, C=0.5, log=print, platt="alt"):
    """Sign-stable feature selection (on the k = 8 model, the one that separates right from wrong), then the four models and the Platt
    rescaling (platt "alt": altitude terms; "band": one per altitude band) on out-of-fold scores. -> (LinearK, out-of-fold P (n, 4))."""
    feats = [f for f in signs if any(f in r["x"] for r in rows)]
    groups = np.array([r["g"] for r in rows])
    w = np.array([r["w"] for r in rows])
    E = np.array([r["e"] for r in rows])
    alts = np.array([r["alt"] for r in rows])
    folds = _folds(groups.tolist())

    def design(fs):
        X = np.array([[r["x"].get(f, 0.0) for f in fs] for r in rows], np.float64)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        return X, mu, sd

    for _ in range(len(feats)):                                  # drop unstable features, weakest first, until every sign holds in every fold
        X, mu, sd = design(feats)
        Xs = (X - mu) / sd
        y = (E <= 8).astype(int)
        coefs = [_fit_lr(Xs[~np.isin(groups, hold)], y[~np.isin(groups, hold)], w[~np.isin(groups, hold)], C)[0] for hold in (folds or [[]])]
        bad = set()
        for j, f in enumerate(feats):
            ss = {float(np.sign(cf[j])) for cf in coefs if abs(cf[j]) > 0.02}
            if (signs[f] and ss - {float(signs[f])}) or (not signs[f] and len(ss) > 1):
                bad.add(f)
        if not bad:
            break
        weak = min(bad, key=lambda f: np.mean([abs(cf[feats.index(f)]) for cf in coefs]))
        log(f"model: dropping {weak} (sign not as expected / not stable across held-out groups; also unstable: {sorted(bad - {weak})})")
        feats = [f for f in feats if f != weak]
    X, mu, sd = design(feats)
    Xs = (X - mu) / sd
    coef, icpt = np.zeros((len(KS), len(feats))), np.zeros(len(KS))
    oof = np.zeros((len(rows), len(KS)))
    for j, k in enumerate(KS):
        y = (E <= k).astype(int)
        coef[j], icpt[j] = _fit_lr(Xs, y, w, C)
        for hold in folds:
            m = np.isin(groups, hold)
            cf, ic = _fit_lr(Xs[~m], y[~m], w[~m], C)
            oof[m, j] = Xs[m] @ cf + ic
        if not folds:
            oof[:, j] = Xs @ coef[j] + icpt[j]
    bands = np.array([band_of(a) for a in alts])
    la = np.array([lalt_of(a) for a in alts])
    cal = {}
    for j, k in enumerate(KS):
        y = (E <= k).astype(int)
        pa = fit_platt_alt(oof[:, j], la, y, w) if platt == "alt" else None
        if pa is not None:
            cal[f"alt,{j}"] = pa
        for b in ["all"] + (sorted(set(bands.tolist())) if platt == "band" else []):     # "all" is the fallback either way
            m = np.ones(len(rows), bool) if b == "all" else bands == b
            if m.sum() >= 40 and 0 < y[m].mean() < 1:
                ac, bc = _fit_lr(oof[m, j:j + 1], y[m], w[m], 1e4)
                if ac[0] > 0:                                    # a Platt slope must keep the order of the scores
                    cal[f"{b},{j}"] = (float(ac[0]), float(bc))
    mdl = LinearK(feats, mu, sd, coef, icpt, cal)
    P = np.empty_like(oof)
    for n in range(len(rows)):
        for j in range(len(KS)):
            P[n, j] = _sigmoid(_platt(cal, j, alts[n], oof[n, j]))
    return mdl, np.maximum.accumulate(P, axis=1)


def isotonic(x, y):
    """Increasing isotonic fit of y on x (pool adjacent violators, equal x merged first). -> (knots x, fitted y), for np.interp."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    ux, inv = np.unique(x, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    mean = np.bincount(inv, weights=y) / cnt
    vals, wts, size = [], [], []
    for m, c in zip(mean, cnt):
        vals.append(m), wts.append(c), size.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, s2 = vals.pop(), wts.pop(), size.pop()
            vals[-1] = (vals[-1] * wts[-1] + v2 * w2) / (wts[-1] + w2)
            wts[-1] += w2
            size[-1] += s2
    return ux, np.repeat(vals, size)


class OrdinalIso:
    """Nadir's model A (atoms-matter/fine-matching, abstention/models.py), kept as a baseline: one ordinal (proportional-odds) logit,
    P(error band <= k) = sigmoid(cut_k - x.w) with four ordered cuts and a single weight vector, then an isotonic recalibration per k fitted
    on out-of-fold scores. No feature selection, no per-band rescaling: the contrast with LinearK is exactly sign-stable features + Platt per
    altitude band. Same predict() as LinearK; not exported to JSON (a baseline, not a candidate to ship)."""

    def __init__(self, feats, mu, sd, coef, cuts, iso):
        self.feats, self.mu, self.sd, self.coef, self.cuts, self.iso = feats, np.asarray(mu), np.asarray(sd), np.asarray(coef), np.asarray(cuts), iso

    def cumulative(self, X):
        return _sigmoid(self.cuts[None, :] - ((X - self.mu) / self.sd) @ self.coef[:, None])

    def predict(self, xs, alts):
        X = np.array([[x.get(f, 0.0) for f in self.feats] for x in xs], np.float64)
        F = self.cumulative(X)
        P = np.column_stack([np.interp(F[:, k], *self.iso[k]) for k in range(len(KS))])
        return np.maximum.accumulate(np.clip(P, 0.0, 1.0), axis=1)


def _ordinal_fit(Xs, band, l2=1.0):
    """Weighted-free proportional-odds fit by L-BFGS: (coef, ordered cuts). band in 0..4 (<=1, 1-2, 2-4, 4-8, >8 sigma)."""
    from scipy.optimize import minimize
    n, d = Xs.shape
    cum = np.array([(band <= k).mean() for k in range(4)]).clip(1e-3, 1 - 1e-3)
    c0 = np.log(cum / (1 - cum))
    start = np.concatenate([np.zeros(d), [c0[0]], np.log(np.maximum(np.diff(c0), 1e-3))])

    def cuts_of(t):
        return t[d] + np.concatenate([[0.0], np.cumsum(np.exp(t[d + 1:]))])

    rows = np.arange(n)

    def nll(t):
        """Loss and its exact gradient (a numeric gradient costs d + 5 passes over every candidate per step: hours on 300k candidates)."""
        eta = Xs @ t[:d]
        F = _sigmoid(cuts_of(t)[None, :] - eta[:, None])
        Fz = np.hstack([np.zeros((n, 1)), F, np.ones((n, 1))])
        fz = Fz * (1.0 - Fz)                                            # sigmoid slope; 0 at the two fixed ends
        P = np.clip(Fz[rows, band + 1] - Fz[rows, band], 1e-12, None)
        hi, lo = fz[rows, band + 1] / P, fz[rows, band] / P             # d log P / d(upper cut), -d log P / d(lower cut)
        g_eta = lo - hi                                                  # d log P / d eta
        g_c = np.zeros(4)
        np.add.at(g_c, band[band < 4], hi[band < 4])
        np.add.at(g_c, band[band > 0] - 1, -lo[band > 0])
        g_c = -g_c / n
        g = np.concatenate([-(Xs.T @ g_eta) / n + l2 * t[:d] / n, [g_c.sum()], np.exp(t[d + 1:]) * np.cumsum(g_c[::-1])[::-1][1:]])
        return -np.log(P).mean() + 0.5 * l2 * (t[:d] ** 2).sum() / n, g

    t = minimize(nll, start, jac=True, method="L-BFGS-B", options=dict(maxiter=300)).x
    return t[:d], cuts_of(t)


def fit_ordinal(rows, l2=1.0, log=print):
    """Nadir's recipe on my candidate rows: standardise, fit the ordinal logit, calibrate each cumulative head with isotonic regression on
    out-of-fold scores (folds = whole sites), refit on everything. -> (OrdinalIso, out-of-fold calibrated P (n, 4))."""
    feats = [f for f in SIGNS if any(f in r["x"] for r in rows)]
    X = np.array([[r["x"].get(f, 0.0) for f in feats] for r in rows], np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    E = np.array([r["e"] for r in rows])
    band = sum((E > k).astype(int) for k in KS)
    groups = np.array([r["g"] for r in rows])
    folds = _folds(groups.tolist())
    oof = np.zeros((len(rows), 4))
    for hold in folds:
        m = np.isin(groups, hold)
        coef, cuts = _ordinal_fit(Xs[~m], band[~m], l2)
        oof[m] = _sigmoid(cuts[None, :] - Xs[m] @ coef[:, None])
    coef, cuts = _ordinal_fit(Xs, band, l2)
    if not folds:
        oof = _sigmoid(cuts[None, :] - Xs @ coef[:, None])
    iso = [isotonic(oof[:, k], (band <= k).astype(float)) for k in range(4)]
    mdl = OrdinalIso(feats, mu, sd, coef, cuts, iso)
    P = np.column_stack([np.interp(oof[:, k], *iso[k]) for k in range(4)])
    log(f"ordinal baseline: {len(rows)} rows, {len(feats)} features, {len(folds)} folds")
    return mdl, np.maximum.accumulate(np.clip(P, 0, 1), axis=1)


class EVModel:
    """base: candidates without verify z; vz: the same plus verify z (None if there was too little data)."""

    def __init__(self, base, vz=None, early_exit=60, meta=None):
        self.base, self.vz, self.early_exit = base, vz, early_exit
        # meta: everything fitted after the probability model, read by abstain.policy / replay. Keys (all optional):
        #   select {"p1": [x, y], "p8": [x, y]}  isotonic maps of the chosen candidate's P1 / P8 (selection-aware recalibration)
        #   lam, lam_rescue {band: margin}       lambda of the EV policy, and of the rescues in ship+EV
        #   p_veto                               ship+EV: refuse ship's answer if its P8 is below this (0 = never)
        #   stop {p_stop, e_stop, rival_p8}      stop-rule constants fitted on the replay (abstain.replay.fit_stop)
        #   stage_yield {band: {stage: {...}}}   points each fine stage added per frame that reached it (abstain.replay.stage_yield)
        #   provenance                           fit runs, git commit, input hashes
        self.meta = dict(meta or {})

    def predict(self, c, cands, ctx, use_vz=True):
        x = AF.cand_vector(c, cands, ctx)
        m = self.vz if (use_vz and self.vz is not None and "vz" in x) else self.base
        return m.predict([x], [ctx["alt"]])[0]

    def recal(self, P):
        """Selection-aware recalibration of the CHOSEN candidate's probabilities (identity when no map was fitted)."""
        return recal(self.meta.get("select"), P)

    def save(self, path):
        json.dump(dict(early_exit=self.early_exit, base=self.base.to_dict(), vz=self.vz.to_dict() if self.vz else None, meta=self.meta),
                  open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(LinearK.from_dict(d["base"]), LinearK.from_dict(d["vz"]) if d.get("vz") else None, d.get("early_exit", 60), d.get("meta"))


def recal(sel, P):
    P = np.asarray(P, np.float64)
    if not sel:
        return P
    p1 = float(np.interp(P[0], *sel["p1"])) if sel.get("p1") else float(P[0])
    p8 = float(np.interp(P[3], *sel["p8"])) if sel.get("p8") else float(P[3])
    p1 = min(p1, p8)
    p2 = float(np.clip(P[1], p1, p8))
    return np.array([p1, p2, float(np.clip(P[2], p2, p8)), p8])


def chosen(rows, P):
    """Per frame, the candidate with the highest EV: {frame: (row index, (f, i))}."""
    best = {}
    for n, r in enumerate(rows):
        ev = float(ev_of(P[n]))
        if r["f"] not in best or ev > best[r["f"]][0]:
            best[r["f"]] = (ev, n)
    return {f: n for f, (_, n) in best.items()}


def fit_select(rows, P, min_frames=50):
    """Isotonic maps of the chosen candidate's out-of-fold P1 and P8 to how often it was right (labels averaged over label-shift draws).
    -> {"p1": [x, y], "p8": [x, y]} or None with too few frames or one class only."""
    by = {}
    for n, r in enumerate(rows):
        by.setdefault((r["f"], r.get("i")), []).append(n)
    pick = chosen(rows, P)
    if len(pick) < min_frames:
        return None
    out = {}
    for key, j, k in (("p1", 0, 1), ("p8", 3, 8)):
        xs, ys = [], []
        for f, n in pick.items():
            dup = by[(f, rows[n].get("i"))]
            ws = np.array([rows[m]["w"] for m in dup])
            xs.append(float(P[n, j]))
            ys.append(float(np.average([rows[m]["e"] <= k for m in dup], weights=ws)))
        if 0 < np.mean(ys) < 1:
            ux, fy = isotonic(xs, ys)
            out[key] = [ux.tolist(), np.asarray(fy).tolist()]
    return out or None


def fit(recs, early_exit=60, coarse=True, signs=None, C=0.5, log=print, group_key="site", kind="linear", platt="alt", label_shift=0.0, select=True):
    """-> (EVModel, rows, out-of-fold P as scored at run time: the verify-z model's where a candidate has a verify z (the ship-anchored
    policy and run_hytes score with use_vz=True, vz "logged"), else the base model's; the chosen candidate's P goes through model.recal).
    lambda, the rescue lambda, p_veto and the selection map are all fitted on these, so the fit sees the scores the runtime uses.
    signs: restrict / override the feature list (e.g. {"li": 1} = inliers only). kind "ordinal": Nadir's ordinal logit + isotonic baseline
    instead (no sign selection, no verify-z model). platt: "alt" (altitude terms) or "band". label_shift: see table()."""
    rows = table(recs, early_exit, coarse, group_key, label_shift)
    if not rows:
        raise ValueError("no candidates to fit on")
    if kind == "ordinal":
        base, oof = fit_ordinal(rows, log=log)
        return EVModel(base, None, early_exit), rows, oof
    sg = dict(signs or SIGNS)
    base, oof = fit_linear(rows, sg, C, log, platt)
    vz_rows = [r for r in rows if "vz" in r["x"]]
    vz = None
    if signs is None and len(vz_rows) >= 200 and len({r["e"] <= 8 for r in vz_rows}) == 2:
        vz, oof_vz = fit_linear(vz_rows, {**{f: SIGNS[f] for f in base.feats}, **VZ_SIGNS}, C, log, platt)
        oof = np.array(oof, copy=True)
        oof[[n for n, r in enumerate(rows) if "vz" in r["x"]]] = oof_vz
    meta = {}
    if select and (sel := fit_select(rows, oof)):
        meta["select"] = sel
    log(f"model: {len(rows)} candidates from {len(recs)} frames; base features {base.feats}; vz model {'on ' + str(len(vz_rows)) if vz else 'off'}; "
        f"platt {platt}; label shift {label_shift:g} m; selection map {'on' if meta.get('select') else 'off'}")
    return EVModel(base, vz, early_exit, meta), rows, oof
