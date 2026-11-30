"""The abstention layer: from everything the coarse and fine stages found for one photo, give one position or "no match".

A wrong answer costs 20 points and "no match" costs nothing, so saying "no match" at the right times is worth as much as finding more
places. All accept / no-match rules live here, so they can be changed and compared on a fixed log without re-running the pipeline:

  accepted(c, cfg)      is one fine candidate good enough to answer with? The fine stage also uses it to decide when to stop.
  decide(rec, cfg)      the answer for one photo: which candidate, by which rule.

SHIP is Nadir best-ship's decision (origin/best-ship 7337356, container/config/mvp.json; nadir/ir_engine.py thr_of): the candidate with
the most inliers among those that pass the geometry checks and the inlier bar (27 for coarse ranks 1-5 in the top5 / regsd / dense stages and for the two-pass second look,
35 in the centre stage and everywhere else, ranks 6+ included); if none, the photometric check (at least 20 inliers, verify z >= 5 and >= 1 above any candidate
more than 600 m away); otherwise no match. Its numbers were tuned on best-ship's own tile retrieval, so they are a starting point to re-fit,
not settled values.

Switches (all off in SHIP), each one an idea to test against the log:
  bar2d            the inlier bar depends on how sure the coarse stage was and on the candidate's coarse rank (abstain_report.py fits it)
  spot_gate        the fine position must land within `near` of the coarse spot it was matched around (best-ship's tiles had
                   "centre inside the tile"; here there is no tile)
  far_sig          rivals and ambiguity measured in sigma of this photo instead of a fixed 600 m
  ambiguity_rho    refuse when a rival elsewhere has >= rho x the inliers ...
  ambiguity_vz     ... unless the answer's verify z beats the rival's by this much (verify z settles it instead of always refusing)
  rival_crop_rho   the same test on the best window elsewhere in the answer's own crop (closes the gap between 8 sigma and the
                   coarse spots' spacing, where a look-alike shares a crop and is never a candidate of its own)
  timeout_min_inl  the fine stage was cut by the deadline: answer only with at least this many inliers (best-ship's revoke_weak = 60
                   protected the same case; its deadline runner still wrote a weak proposal at timeout)
"""
import math

SHIP = dict(accept_thr=27, fallback_accept_thr=35, centre_accept_thr=35, topk=5, top_stages=("top5", "regsd", "dense"),
            verify=(20, 5.0, 1.0), far_m=600.0, far_sig=None,
            ambiguity_rho=None, ambiguity_vz=None, rival_crop_rho=None,
            bar2d=None, spot_gate=False, timeout_min_inl=None)


def _cfg(cfg):
    return {**SHIP, **(cfg or {})}


def _bin(v, edges):
    if v is None:
        return 0
    return sum(v >= e for e in edges)


def bar2d_of(c, rec, b):
    """b = dict(conf=<record field>, conf_edges=[...], rank_edges=[...], alt_edges=[...] (optional), table={"i,j,k": bar}): the inlier bar for
    a candidate from the frame's coarse confidence bin, the candidate's coarse-rank bin and the altitude bin."""
    i = _bin((rec or {}).get(b["conf"]), b["conf_edges"])
    j = _bin(c["rank"], b["rank_edges"])
    k = _bin((rec or {}).get("alt"), b.get("alt_edges", []))
    return b["table"].get(f"{i},{j},{k}", b.get("default", 35))


def thr_of(c, cfg=None, rec=None):
    """Inlier bar of a candidate: accept_thr for the first topk spots in the full-crop stages, the fallback bar elsewhere; bar2d replaces both."""
    cfg = _cfg(cfg)
    if cfg["bar2d"]:
        return bar2d_of(c, rec, cfg["bar2d"])
    if c["stage"] == "two_pass" or (c["rank"] <= cfg["topk"] and c["stage"] in cfg["top_stages"]):
        return cfg["accept_thr"]       # best-ship's second_pass accepts at accept_thr itself, not through thr_of
    if c["stage"] == "centre" and cfg.get("centre_accept_thr") is not None:
        return cfg["centre_accept_thr"]
    return cfg["fallback_accept_thr"]


def accepted(c, cfg=None, rec=None):
    cfg = _cfg(cfg)
    if not c["ok"] or c["pos"] is None or c["inliers"] < thr_of(c, cfg, rec):
        return False
    return not (cfg["spot_gate"] and c.get("in_near") is False)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _where(c):
    return c["pos"] if c.get("pos") is not None else c["spot"]


def far_of(rec, cfg):
    sig = rec.get("sig") or rec.get("fine", {}).get("sig")
    return cfg["far_sig"] * sig if cfg["far_sig"] and sig else cfg["far_m"]


def decide(rec, cfg=None):
    """rec: the photo's record with rec["fine"] from fine.stages. -> dict(i: index into fine cands or None, rule, pos)."""
    cfg = _cfg(cfg)
    fine = rec["fine"]
    cands, far_d = fine["cands"], far_of(rec, cfg)
    acc = [i for i, c in enumerate(cands) if accepted(c, cfg, rec)]
    if acc:
        b = max(acc, key=lambda i: (cands[i]["inliers"], -i))
        cb = cands[b]
        rivals = [c for c in cands if c["ok"] and _dist(_where(c), _where(cb)) > far_d]
        far = max([c["inliers"] for c in rivals] + [0])
        out = dict(i=b, rule="inliers", pos=cb["pos"], far=far)
        if cfg["ambiguity_rho"] and far >= cfg["ambiguity_rho"] * cb["inliers"]:
            rv = max([c.get("vz") for c in rivals if c.get("vz") is not None] + [-9.0])
            if not (cfg["ambiguity_vz"] is not None and cb.get("vz") is not None and cb["vz"] >= rv + cfg["ambiguity_vz"]):
                return dict(i=None, rule="ambiguous", pos=None, far=far)
            out["rule"] = "inliers_vz"
        if cfg["rival_crop_rho"] and cb.get("rival_crop", 0) >= cfg["rival_crop_rho"] * cb["inliers"]:
            return dict(i=None, rule="rival_in_crop", pos=None, far=far)
        if cfg["timeout_min_inl"] and fine.get("timed_out") and cb["inliers"] < cfg["timeout_min_inl"]:
            return dict(i=None, rule="weak_at_timeout", pos=None, far=far)
        return out
    if cfg["verify"]:
        T, Z, m = cfg["verify"]
        vz = [(i, c) for i, c in enumerate(cands) if c.get("vz") is not None]
        ok = [(i, c) for i, c in vz if c["inliers"] >= T and c["pos"] is not None and not (cfg["spot_gate"] and c.get("in_near") is False)]
        if ok:
            b, cb = max(ok, key=lambda t: t[1]["vz"])
            far = max([c["vz"] for _, c in vz if _dist(_where(c), _where(cb)) > far_d] + [-9.0])
            if cb["vz"] >= Z and cb["vz"] >= far + m:
                if cfg["timeout_min_inl"] and fine.get("timed_out") and cb["inliers"] < cfg["timeout_min_inl"]:
                    return dict(i=None, rule="weak_at_timeout", pos=None, far=far)
                return dict(i=b, rule="verify", pos=cb["pos"], far=far)
    return dict(i=None, rule="none", pos=None)


def coarse_only(rec, cfg=None):
    """Baseline without the fine stage: always answer with the coarse stage's first spot."""
    spots = rec.get("fine", {}).get("coarse_spots") or []
    return dict(i=None, rule="coarse", pos=spots[0] if spots else None)


CF_Z = 5.1      # best-ship's coarse fallback (nadir/coarse_fallback.py, 63b0e06): z_min picked on d1 half A + 60 hard negatives


def ship_cf(rec, cfg=None, z_min=CF_Z):
    """best-ship's shipped decision plus its default-off coarse fallback: a frame ship leaves unanswered is answered with the token search's
    reported-metadata rank-1 spot when that spot's confidence z is >= z_min. A baseline for the learned rescue in decide_ship_ev."""
    d = decide(rec, cfg)
    if d["pos"] is not None:
        return d
    z, rep = rec.get("z_reported"), rec.get("reported") or []
    if z is not None and z > -1e8 and z >= z_min and rep:
        return dict(i=None, rule="coarse_fallback", pos=list(rep[0]))
    return d


GATE_Z, GATE_INFO = 7.0, 0.926    # the guarded coarse gate (the team's decision 10): token z threshold; least share of informative cells


def guard_ok(rec, info_min=None):
    """best-ship's flat-photo guard, share check only: False (no coarse-only answer) when fewer than info_min (the record's flat_min_frac,
    else 0.926) of the canvas's valid token cells have a pixel standard deviation >= 4.13 (best-ship got many wrong coarse answers on grey
    and cloud frames without it). A record with no info_frac counts as flat. It blocks coarse-only answers only, rescue included."""
    info = rec.get("info_frac")
    return info is not None and info >= (rec.get("flat_min_frac", GATE_INFO) if info_min is None else info_min)


def gate(rec, cfg=None, z_min=None, info_min=None, guard=True):
    """The guarded coarse gate = full_v's last-answer rule, the baseline the abstention layer has to beat: ship, and where ship leaves a
    frame unanswered, a coarse-only answer when its z >= z_min and the frame is not flat (guard_ok). full_v records (z_sweep present):
    Q1's rank 1 with the sweep's z, z_min = the record's last_answer_z (the runtime setting), else 7. MVP logs: the reported-metadata
    rank 1 with z_reported. The guard only blocks coarse-only answers: an accepted fine match stands. i = -2 marks a coarse answer."""
    d = decide(rec, cfg)
    if d["pos"] is not None:
        return d
    z_min = rec.get("last_answer_z", GATE_Z) if z_min is None else z_min
    if "z_sweep" in rec:
        z, spot = rec.get("z_sweep"), ((rec.get("fine") or {}).get("coarse_spots") or [None])[0]
    else:
        z, spot = rec.get("z_reported"), (rec.get("reported") or [None])[0]
    hit = z is not None and z > -1e8 and z >= z_min and spot is not None
    if hit and (not guard or guard_ok(rec, info_min)):
        return dict(i=-2, rule="coarse_gate", pos=list(spot))
    return dict(d, rule="flat" if hit else d["rule"])


def coarse_match(rec, ctx, pos):
    """The coarse pseudo-candidate (abstain.model.candidates, index < 0) at a coarse answer's place, or None."""
    from abstain.model import candidates
    cs = [(c, i) for c, i in candidates(rec, ctx, True) if i < 0]
    if not cs or pos is None:
        return None
    c, i = min(cs, key=lambda t: _dist(t[0]["pos"], pos))
    return (c, i) if _dist(c["pos"], pos) <= ctx["near"] else None


def variant(**kw):
    return lambda rec: decide(rec, kw)


# ---------------------------------------------------------------- expected-points layer (abstain.model): answer = argmax EV if EV > lambda
EV_CFG = dict(coarse=True, vz="cascade", delta=3.0, timeout_extra=2.0, p_stop=0.97, e_stop=8.0, rival_p8=0.1, vz_s=3.0)


def lam_of(lam, alt):
    """lambda: a number, or {altitude band (abstain.model.BANDS index, int or str): margin}."""
    from abstain.model import band_of
    if isinstance(lam, dict):
        b = band_of(alt)
        return float(lam.get(b, lam.get(str(b), lam.get("all", 0.0))))
    return float(lam or 0.0)


def _scored(cands_c, all_c, ctx, model):
    from abstain.model import ev_of
    out = []
    for c, i in cands_c:
        P = model.predict(c, all_c, ctx, use_vz=False)
        out.append(dict(c=c, i=i, P=P, ev=float(ev_of(P))))
    return out


def _best(sc, model):
    """The candidate of highest EV, with its P and EV after the selection-aware recalibration (abstain.model.EVModel.recal): the best of
    many noisy estimates is optimistic, and that map was fitted on exactly such winners."""
    from abstain.model import ev_of
    b = dict(max(sc, key=lambda s: s["ev"]))
    if hasattr(model, "recal"):
        b["P"] = model.recal(b["P"])
        b["ev"] = float(ev_of(b["P"]))
    return b


def _stop_cfg(model, cfg):
    return {**EV_CFG, **((getattr(model, "meta", None) or {}).get("stop") or {}), **(cfg or {})}


def _cascade(sc, ctx, lam, delta):
    """The fine candidates worth a verify z: the best, and the best one more than 8 sigma from it, when the call could change the answer
    (best EV within delta of lambda, or the two places within delta of each other)."""
    fine = sorted([s for s in sc if s["c"].get("stage") != "coarse"], key=lambda s: -s["ev"])
    if not fine:
        return []
    b = fine[0]
    rival = next((s for s in fine[1:] if math.hypot(s["c"]["pos"][0] - b["c"]["pos"][0], s["c"]["pos"][1] - b["c"]["pos"][1]) > 8 * ctx["sig"]), None)
    close = rival is not None and b["ev"] - rival["ev"] < delta
    if abs(b["ev"] - lam) < delta or close:
        return [b] + ([rival] if close else [])
    return []


def decide_ev(rec, model, lam=0.0, cfg=None, exclude=None):
    """The expected-points decision on a record. cfg: EV_CFG overrides; vz "none" (never), "logged" (use every logged verify z), "cascade"
    (only where _cascade would have called it). exclude: a place (vetoed) whose candidates within 8 sigma are not considered. The flat-photo
    guard (guard_ok) removes the coarse-only candidates. -> dict(i: fine.cands index, < 0 = a coarse spot, None = no match; rule; pos; ev; p8; n_vz)."""
    from abstain import features as AF
    from abstain.model import candidates, ev_of
    cfg = {**EV_CFG, **(cfg or {})}
    ctx = AF.context(rec, model.early_exit)
    all_c = (rec.get("fine") or {}).get("cands") or []
    L = lam_of(lam, ctx["alt"]) + (cfg["timeout_extra"] if (rec.get("fine") or {}).get("timed_out") else 0.0)
    cs = [(c, i) for c, i in candidates(rec, ctx, cfg["coarse"]) if (i >= 0 or guard_ok(rec))
          and (exclude is None or _dist(c["pos"], exclude) > 8 * ctx["sig"])]
    sc = _scored(cs, all_c, ctx, model)
    if not sc:
        return dict(i=None, rule="none", pos=None, ev=None, p8=None, n_vz=0)
    pick = [s for s in sc if s["c"].get("vz") is not None] if cfg["vz"] == "logged" else \
        [s for s in _cascade(sc, ctx, L, cfg["delta"]) if s["c"].get("vz") is not None] if cfg["vz"] == "cascade" else []
    for s in pick:
        s["P"] = model.predict(s["c"], all_c, ctx, use_vz=True)
        s["ev"] = float(ev_of(s["P"]))
    b = _best(sc, model)
    out = dict(ev=round(b["ev"], 3), p8=round(float(b["P"][3]), 4), n_vz=len(pick) if cfg["vz"] == "cascade" else 0)
    if b["ev"] <= L:
        return dict(out, i=None, rule="none", pos=None)
    return dict(out, i=b["i"], rule="ev_coarse" if b["i"] < 0 else "ev", pos=b["c"]["pos"])


def decide_ship_ev(rec, model, lam=None, p_veto=None, cfg=None, base=None):
    """Ship-anchored expected points (the default candidate to ship): every learned gate on this project lost to best-ship's hand rule on
    held-out data, so keep ship's answer where it answers and use the model only at the edges:
      ship answers c_s   -> answer c_s, unless its P8 (recalibrated) is below p_veto: "veto" (p_veto 0 = never)
      ship abstains      -> the EV decision with the rescue margin lambda (decide_ev): "rescue_ev" / "rescue_ev_coarse"
    lam / p_veto default to the fitted values in model.meta (lam_rescue, p_veto). base: the hand rule to anchor on (default decide = ship;
    gate = the guarded coarse gate, whose coarse answers are vetoed on their coarse pseudo-candidate's P8)."""
    from abstain import features as AF
    from abstain.model import ev_of
    meta = getattr(model, "meta", None) or {}
    lam = meta.get("lam_rescue", meta.get("lam", 0.0)) if lam is None else lam
    p_veto = float(meta.get("p_veto", 0.0) if p_veto is None else p_veto)
    s = (base or decide)(rec)
    if s["pos"] is not None:
        ctx = AF.context(rec, model.early_exit)
        all_c = rec["fine"]["cands"]
        if s["i"] is not None and s["i"] >= 0:
            c = all_c[s["i"]]
        else:
            m = coarse_match(rec, ctx, s["pos"])
            if m is None:
                return dict(s, ev=None, p8=None, n_vz=0)
            c = m[0]
        P = model.recal(model.predict(c, all_c, ctx, use_vz=True))
        out = dict(s, ev=round(float(ev_of(P)), 3), p8=round(float(P[3]), 4), n_vz=0)
        if P[3] >= p_veto:
            return out
        # vetoed: decide again without the vetoed place (with rescue off, lam is out of reach and this stays no_match)
        d = decide_ev(rec, model, lam, cfg, exclude=s["pos"])
        return dict(d, rule=f"veto_rescue_{d['rule']}") if d["pos"] is not None else dict(out, i=None, rule="veto", pos=None)
    d = decide_ev(rec, model, lam, cfg)
    return dict(d, rule=f"rescue_{d['rule']}") if d["pos"] is not None else d


def stop_ev(cands, ctx, model, cfg=None):
    """Live stop rule for fine.stages (stop_fn): stop once the best place is safe (P(within 8 sigma) >= p_stop, EV >= e_stop) and no other
    place more than 8 sigma away is still plausible. The coarse spot never stops the chain."""
    from abstain import features as AF
    cfg = _stop_cfg(model, cfg)
    el = AF.eligible(cands)
    if not el:
        return False
    sc = _scored([(c, k) for k, c in enumerate(el)], cands, ctx, model)
    b = _best(sc, model)
    if b["P"][3] < cfg["p_stop"] or b["ev"] < cfg["e_stop"]:
        return False
    far = [s for s in sc if math.hypot(s["c"]["pos"][0] - b["c"]["pos"][0], s["c"]["pos"][1] - b["c"]["pos"][1]) > 8 * ctx["sig"]]
    return not any(s["P"][3] > cfg["rival_p8"] for s in far)


def verify_pick_ev(cands, left, ctx, model, lam=0.0, cfg=None):
    """Live verify-z choice for fine.stages (verify_pick): the cascade's candidates, if a call fits in the time left."""
    from abstain import features as AF
    cfg = {**EV_CFG, **(cfg or {})}
    if left < cfg["vz_s"] + 0.5:
        return []
    el = AF.eligible(cands)
    sc = _scored([(c, k) for k, c in enumerate(el)], cands, ctx, model)
    return [s["c"] for s in _cascade(sc, ctx, lam_of(lam, ctx["alt"]), cfg["delta"])]


POLICIES = dict(
    ship=decide,
    ship_amb07=variant(ambiguity_rho=0.7),
    ship_amb07_vz=variant(ambiguity_rho=0.7, ambiguity_vz=1.0, far_sig=8.0),
    ship_spot_gate=variant(spot_gate=True),
    ship_rival_crop=variant(rival_crop_rho=0.7),
    ship_timeout60=variant(timeout_min_inl=60),
    ship_no_verify=variant(verify=None),
    coarse_only=coarse_only,
    ship_cf=ship_cf,
    ship_cf_556=lambda rec: ship_cf(rec, z_min=5.56),        # best-ship 7337356's coarse-final z (mvp.json), on our z for comparison only
    gate=gate,                                               # full_v's last-answer rule with the flat guard: the baseline to beat
    gate_noguard=lambda rec: gate(rec, guard=False),         # the same without the guard, to show what the guard does
)
