"""The post-fine decision rules of the final pipeline, all behind settings (cfg final_rules = False: the shipped chain, untouched).

Order, on one frame after fine matching (map coordinates only, nothing sees the truth):
  1. veto of a FINE answer (the answer came from a fine match, not the coarse last-answer rule), each rule on its own switch:
       pose_veto        the answer's homography scale is off by more than `pose_scale_max` (fraction; 0.25 = 25 %): drop it.
                        On the fit side 3 of the 4 fine wrong answers had scale off by 26-48 % while correct wrong-metadata answers have
                        |log scale| p90 0.147 (dotheselogsmatter, 13 Nov).
       answer_z_veto    the photometric verify z of the accepted placement (fine `log_answer_z`) is below `answer_z_min`: drop it.
                        The threshold comes from fit_answer_z() on a logging run; there is no default value.
  2. rescue of a frame with no answer (or whose answer was just vetoed):
       corroborate      the best fine place (>= 12 inliers) whose soft vote of the six coarse rankers reaches `corroborate_t`
                        (abstain.corroborate). A vetoed place is excluded (within 8 sigma), so a veto is never undone.
  3. switch (abstention v4, `switch_model` = path of the model JSON): an answer sent from a fine match (the gate's or a rescue's) moves to the
       member of the same place that abstain/switch.py predicts most precise. It never adds or removes an answer.
     position (abstention v5, `position_rule` = "ivw4", with `switch_model`): instead of one member, the inverse-variance mean of the
       place's members within 4 sigma, variance from the same model (abstain/position.py). Never adds or removes an answer either.
Aakash's `conf_rules` (ratio rescue, consensus) stay a separate switch and are NOT part of the final preset: on the C1 records they add
+0.001 to +0.004 over corroboration alone and bring 2 false accepts on masked HN120.
"""
import math

from abstain import corroborate as C
from abstain.place import places

DEFAULTS = dict(final_rules=False, pose_veto=None, answer_z_min=None, corroborate_t=None, pose_scale_max=0.25, corro_safe=False, switch_model=None,
                second_rescue=None, swap_vote_max=None, position_rule=None, position_min_alt=None)


def _position_alt_ok(cfg, frec):
    """2 Dec: position_min_alt (m) set -> the position rule runs only at or above that height above ground (the height the matcher switch
    NADIR_ADAPTER_MAX_ALT uses): where the frozen s250 matched, the matcher switch_v4 was fitted on. Unset -> every height."""
    m = cfg.get("position_min_alt")
    if m is None:
        return True
    h = frec.get("height_agl_m")
    return float(h if h is not None else frec.get("alt") or 0.0) >= float(m)
SWITCH_WHY = ("fine", "corroborate", "corro_safe")      # answers sent from a fine match; coarse answers (last_answer, consensus) have no members
_SWITCH = {}


def _switch_model(path):
    """The switch model's JSON (abstain/switch.py), loaded once. A relative path is taken from the repo root."""
    if path not in _SWITCH:
        import os
        from abstain import switch as SW
        full = path if os.path.isabs(path) else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
        _SWITCH[path] = SW.load(full)
    return _SWITCH[path]
EXCLUDE_SIGMA = 8.0
SAME_M = 2.0            # the answer's position and its candidate's position come from the same homography: they agree to well under 2 m


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def answer_cand(cands, ans_xy):
    """The fine candidate the answer was sent from (its position matches the answer), or None."""
    near = [c for c in cands if c.get("pos") is not None and _dist(c["pos"], ans_xy) <= SAME_M]
    return max(near, key=lambda c: c.get("inliers", 0)) if near else None


def veto_reason(cfg, frec, ans_xy):
    """-> "pose" / "answer_z" / None for a fine answer at ans_xy."""
    c = answer_cand(frec["fine"]["cands"], ans_xy)
    if c is None:
        return None
    hs = c.get("h_scale")
    if cfg.get("pose_veto") and hs and abs(math.log(hs)) > math.log(1.0 + float(cfg.get("pose_scale_max", 0.25))):
        return "pose"
    z = frec["fine"].get("answer_z")
    if cfg.get("answer_z_min") is not None and isinstance(z, (int, float)) and z < float(cfg["answer_z_min"]):
        return "answer_z"
    return None


FAMILY_DEFAULT = dict(families=dict(token=["reported", "searched"], edge=["cfog_fine", "cfog_coarse", "struct"]),
                      require=["token", "edge"], unique=True)


def family_backing(frec, p, families):
    """3 Dec family rule: the families (name -> ranker keys of the record) that BACK place p: at least one of the family's rankers has its
    top-1 spot within the vote radius (abstain.corroborate.radius = max(128 m, 8 sigma)) of the place. "searched" is the token sweep's list."""
    rad = C.radius(frec)
    out = []
    for name, keys in families.items():
        for k in keys:
            lst = frec.get(k) or []
            if lst and _dist(lst[0], p["pos"]) <= rad:
                out.append(name)
                break
    return out


def rescue_family(cfg, frec, exclude=None, out=None):
    """3 Dec family rule (cfg corro_family_rule, default off): instead of a summed vote and a threshold, each ranker FAMILY counts once.
    The places backed by every family in `require` are the candidates; with `unique` on, more than one such place declines the frame
    (ambiguous); otherwise the one with the most inliers. The place must then pass safe_checks as corro_safe does (margin, the
    "n of" confirmations, the altitude cap). -> (place, number of families backing it) or (None, that number or None)."""
    rule = {**FAMILY_DEFAULT, **(cfg.get("corro_family_rule") or {})}
    allp = places(frec)
    ps = allp
    if exclude is not None:
        ps = [p for p in ps if _dist(p["pos"], exclude) > EXCLUDE_SIGMA * frec["sig"]]
    if not ps:
        return None, None
    back = [family_backing(frec, p, rule["families"]) for p in ps]
    cand = [i for i, b in enumerate(back) if all(f in b for f in rule["require"])]
    if out is not None:
        out["family_candidates"] = len(cand)
    if not cand:
        return None, max((len(b) for b in back), default=0)
    if rule.get("unique") and len(cand) > 1:
        if out is not None:
            out["family_ambiguous"] = True
        return None, len(back[cand[0]])
    i = max(cand, key=lambda j: ps[j]["inliers"])
    ok, chk = safe_checks(cfg, frec, ps[i], allp, float(len(back[i])))
    if out is not None:
        out.update(chk, families=back[i])
    return (ps[i], len(back[i])) if ok else (None, len(back[i]))


def rescue(cfg, frec, exclude=None, out=None):
    """-> (place, score) of the best corroborated place reaching corroborate_t, else (None, score or None).
    With corro_safe on, the place must also pass safe_checks (out, if given, receives which checks passed).
    With corro_family_rule set, rescue_family decides instead (no vote score, no corroborate_t)."""
    if cfg.get("corro_family_rule"):
        return rescue_family(cfg, frec, exclude, out)
    t = cfg.get("corroborate_t")
    if t is None:
        return None, None
    allp = places(frec)
    ps = allp
    if exclude is not None:
        ps = [p for p in ps if _dist(p["pos"], exclude) > EXCLUDE_SIGMA * frec["sig"]]
    if not ps:
        return None, None
    sc = [C.score(frec, p) for p in ps]
    i = max(range(len(ps)), key=sc.__getitem__)
    if sc[i] < float(t):
        return None, sc[i]
    if cfg.get("corro_safe"):
        ok, chk = safe_checks(cfg, frec, ps[i], allp, sc[i])
        if out is not None:
            out.update(chk)
        if not ok:
            return None, sc[i]
    return ps[i], sc[i]


def rescue_v11(rule_cfg, frec, exclude=None):
    """The v1.1 preset's rescue (branch final-v1, configs/final_v1.json), as a second path: the highest-scoring place the family /
    look-alike rule allows, answered if its corroboration score reaches t. rule_cfg: dict(t=1.652, rule=dict(families=2, lookalike=0.7)).
    -> place or None."""
    ps = places(frec)
    if exclude is not None:
        ps = [p for p in ps if _dist(p["pos"], exclude) > EXCLUDE_SIGMA * frec["sig"]]
    if not ps:
        return None
    sc = [C.score(frec, p) for p in ps]
    for i in sorted(range(len(ps)), key=lambda j: -sc[j]):
        if C.allowed(frec, ps[i], ps, rule_cfg.get("rule")):
            return ps[i] if sc[i] >= float(rule_cfg["t"]) else None
    return None


# ---------------------------------------------------------------- corro_safe (14 Nov): look-alike checks on a corroborated place
# Corroboration on final-v1 gains d1raw +0.022 / held out +0.010 but raises truth-masked d1 false accepts 4 -> 19 of 500 (job 808167):
# with the true place removed, the rankers can still agree on a look-alike. corro_safe keeps the vote and adds independent checks:
#   reach   (required)  min(z_sweep, z_reported) >= corro_reach_z. Token-search peak strength separates in-reach from out-of-reach frames
#                       (AUC 0.92, docs/fine_confidence/CONF_RULES_STRATEGY.md); a masked frame has lost its true peak.
#   then at least corro_need of:
#   verify              the place's best CFOG verify z >= corro_verify_z and >= 1 above any verify z more than 600 m away (photometric)
#   margin              the place's best inliers >= corro_margin x those of any place more than 340 m away (no rival = pass)
#   pose                the strongest member's homography scale within corro_pose_scale and rotation within corro_pose_rot deg
#                       (the photo is rendered at the metadata's scale and heading, so a true match is near identity)
#   strong vote         with corro_strong_t set, a vote >= corro_strong_t needs only the reach check.
#   vz_min    (optional) the place's best verify z >= corro_vz_min (a missing verify z fails)
#   high alt  (optional) at or above corro_high_alt_m the place needs verify z >= corro_high_vz. On the C1 records 5 of corroboration's 8
#             wrong rescues were above 1500 m (water sets), its right ones median 300 m.
# corro_reach_z = "off" (or a negative number) switches the reach check off.
# corro_checks: which of verify / margin / pose count toward corro_need (default all three).
SAFE_DEFAULTS = dict(corro_safe=False, corro_reach_z=4.5, corro_need=1, corro_verify_z=5.0, corro_margin=2.0, corro_pose_scale=0.25,
                     corro_pose_rot=10.0, corro_strong_t=None, corro_vz_min=None, corro_high_alt_m=None, corro_high_vz=2.0,
                     corro_checks=("verify", "margin", "pose"), corro_require=(), corro_vz_family=2.5, corro_n_min=3, corro_inl_min=20,
                     corro_hull_min=0.06)
# abstention v3 (rule e20 of the autoresearch loop): corro_require lists checks that must pass (e.g. ["margin"]); corro_checks may also
# name "vz" (place verify z >= corro_vz_family), "n" (>= corro_n_min matches agree on the place), "inl" (>= corro_inl_min inliers) and
# "hull" (strongest member's inlier hull >= corro_hull_min of the query), each counted toward corro_need.
# abstention v4 (rule e21): "geom" = n OR inl as one check. The v3 GPU run's extra truth-masked false accept passed on n + inl alone.
VERIFY_FAR_M, MARGIN_FAR_M = 600.0, 340.0


def _c(cfg, k):
    v = cfg.get(k)
    return SAFE_DEFAULTS[k] if v is None else v


def safe_checks(cfg, frec, p, allp, score):
    """-> (ok, dict of each check's result). p, allp: places from abstain.place.places (x in place.FEATS order)."""
    from abstain.place import FEATS, POSE_R, POSE_S
    x = dict(zip(FEATS, p["x"]))
    zs = [z for z in (frec.get("z_sweep"), frec.get("z_reported")) if isinstance(z, (int, float))]
    rz = _c(cfg, "corro_reach_z")
    reach = rz == "off" or float(rz) < 0 or (bool(zs) and min(zs) >= float(rz))
    far_vz = [c["vz"] for c in frec["fine"]["cands"] if c.get("vz") is not None and c.get("pos") is not None
              and _dist(c["pos"], p["pos"]) > VERIFY_FAR_M]
    verify = x["vz_missing"] < 0.5 and x["vz"] >= float(_c(cfg, "corro_verify_z")) and x["vz"] >= max(far_vz + [-9.0]) + 1.0
    rivals = [q["inliers"] for q in allp if q is not p and _dist(q["pos"], p["pos"]) > MARGIN_FAR_M]
    margin = not rivals or p["inliers"] >= float(_c(cfg, "corro_margin")) * max(rivals)
    pose = (not p.get("pose_missing") and x["pose_s"] * POSE_S <= math.log(1.0 + float(_c(cfg, "corro_pose_scale")))
            and x["pose_r"] * POSE_R <= float(_c(cfg, "corro_pose_rot")))
    st = _c(cfg, "corro_strong_t")
    strong = st is not None and score >= float(st)
    use = set(_c(cfg, "corro_checks"))
    ratio = False
    if "ratio" in use:      # Aakash's ratio rescue (nadirx/conf_rules.py) must pick a candidate at this place (within 8 sigma)
        from nadirx import conf_rules as CR
        r = CR.ratio_rescue(frec["fine"]["cands"], frec["fine"].get("coarse_spots") or [], CR.params(cfg))
        ratio = r is not None and _dist(r["cand"]["pos"], p["pos"]) <= EXCLUDE_SIGMA * frec["sig"]
    vzp = None if x["vz_missing"] >= 0.5 else float(x["vz"])
    a = _strongest(frec, p)
    fam = dict(verify=verify, margin=margin, pose=pose, ratio=ratio,
               vz=vzp is not None and vzp >= float(_c(cfg, "corro_vz_family")),
               n=int(p.get("n") or 1) >= int(_c(cfg, "corro_n_min")),
               inl=int(p["inliers"]) >= int(_c(cfg, "corro_inl_min")),
               hull=a is not None and float(a.get("hull") or a.get("spread") or 0.0) >= float(_c(cfg, "corro_hull_min")))
    fam["geom"] = fam["n"] or fam["inl"]      # v4 (rule e21): agreeing matches and inliers are ONE geometry family, never two votes
    req = set(_c(cfg, "corro_require"))
    n = sum(int(fam[k]) for k in use if k in fam and k not in req)
    req_ok = all(fam.get(k, False) for k in req)
    vz = None if x["vz_missing"] >= 0.5 else float(x["vz"])
    vmin = _c(cfg, "corro_vz_min")
    vz_ok = vmin is None or (vz is not None and vz >= float(vmin))
    ha = _c(cfg, "corro_high_alt_m")
    h_cap = float(frec.get("alt") or 0.0)     # metadata altitude above take-off (default)
    if ha is not None and cfg.get("corro_high_alt_ref") == "agl" and frec.get("_agl_at") is not None:
        h_cap = float(frec["_agl_at"](*p["pos"]))     # 3 Dec: height above the DEM ground under this place (pipeline.py sets _agl_at)
    alt_ok = ha is None or h_cap < float(ha) or (vz is not None and vz >= float(_c(cfg, "corro_high_vz")))
    ok = reach and vz_ok and alt_ok and req_ok and (strong or n >= int(_c(cfg, "corro_need")))
    return ok, dict(reach=reach, strong=strong, vz_ok=vz_ok, alt_ok=alt_ok, h_cap=round(h_cap, 1), passed=ok, **fam)


def _strongest(frec, p):
    """The fine candidate at the place's position with the most inliers (the place's strongest member), or None."""
    near = [c for c in frec["fine"]["cands"] if c.get("pos") is not None and _dist(c["pos"], p["pos"]) <= 1e-6]
    return max(near, key=lambda c: int(c.get("inliers") or 0)) if near else None


def apply(cfg, final, frec, to_xy, to_ll, guess_ll=None):
    """final: the pipeline's decision so far (dict status / lat / lon / conf / why). frec: abstain_rec.build record (map coordinates).
    -> (decision, info). The decision is `final` itself when no rule fires."""
    info = dict(veto=None, rescue=None, score=None, t={})
    excl = None
    import time as _time
    _t = [_time.perf_counter()]

    def lap(k):     # 2 Dec timing: time of each step since the previous lap, in info["t"] (milliseconds)
        n = _time.perf_counter()
        info["t"][k] = round(1000.0 * (n - _t[0]), 3)
        _t[0] = n
    if final["status"] == "match" and final.get("why") == "fine":
        ans = to_xy(final["lat"], final["lon"])
        why = veto_reason(cfg, frec, ans)
        if why:
            info["veto"], excl = why, ans
            final = dict(status="no_match", lat=None if guess_ll is None else float(guess_ll[0]), lon=None if guess_ll is None else float(guess_ll[1]),
                         conf=None, why=f"{why}_veto")
    lap("veto")
    if cfg.get("swap_vote_max") is not None and cfg.get("second_rescue") and final["status"] == "match" and final.get("why") == "fine":
        # abstention v5 swap: the gate sent a fine answer that no coarse ranker supports (its place's corroboration score below
        # swap_vote_max) while another place passes the v1.1 rescue rule (scored with the answer's place left out): send that place.
        ans = to_xy(final["lat"], final["lon"])
        near = [p for p in places(frec) if _dist(p["pos"], ans) <= EXCLUDE_SIGMA * frec["sig"]]
        s_ans = max((C.score(frec, p) for p in near), default=0.0)
        if s_ans < float(cfg["swap_vote_max"]):
            alt = rescue_v11(cfg["second_rescue"], frec, exclude=ans)
            if alt is not None:
                ll = to_ll(*alt["pos"])
                final = dict(final, lat=float(ll[0]), lon=float(ll[1]), why="fine")
                info["swap"] = dict(vote_was=round(s_ans, 3), inliers=int(alt["inliers"]))
    lap("swap")
    if final["status"] != "match":
        chk = {}
        p, s = rescue(cfg, frec, excl, chk)
        lap("rescue")
        info["score"] = None if s is None else round(float(s), 3)
        if chk:
            info["safe"] = chk                 # logged on every frame that reached the vote threshold, for the read-out
        why = "corro_safe" if cfg.get("corro_safe") else "corroborate"
        if p is None and cfg.get("second_rescue"):
            # abstention v5: where the first rescue declines, the v1.1 preset's rescue (rescue_v11) may still answer
            p, why = rescue_v11(cfg["second_rescue"], frec, excl), "corroborate"
            if p is not None:
                info["second_rescue"] = True
        lap("rescue2")
        if p is not None:
            ll = to_ll(*p["pos"])
            final = dict(status="match", lat=float(ll[0]), lon=float(ll[1]), conf=0.3, why=why)
            info["rescue"] = dict(inliers=p["inliers"], n=p["n"])
        elif cfg.get("corro_consensus") and excl is None:
            # still unanswered: Aakash's coarse consensus (nadirx/conf_rules.py): min(z_sweep, z_reported) >= 4.5 and >= 2 non-token rankers
            # at Q1[0] -> Q1[0]. A frame whose fine answer was just vetoed is not answered from coarse.
            from nadirx import conf_rules as CR
            q1 = frec["fine"].get("coarse_spots") or []
            lists = {k: frec.get(k) for k in CR.LISTS if frec.get(k)}
            k = CR.consensus(lists, frec.get("z_sweep"), frec.get("z_reported"), q1, CR.params(cfg))
            if k is not None:
                ll = to_ll(*q1[0])
                final = dict(status="match", lat=float(ll[0]), lon=float(ll[1]), conf=0.1, why="corro_consensus")
                info["consensus"] = k
        lap("consensus")
    if cfg.get("switch_model") and cfg.get("position_rule") and final["status"] == "match" and final.get("why") in SWITCH_WHY \
            and _position_alt_ok(cfg, frec):
        # abstention v5: send the inverse-variance mean of the answered place's members (variance from the switch model), abstain/position.py
        from abstain import position as PO
        ans = to_xy(final["lat"], final["lon"])
        if frec.get("_fill_jack"):     # 2 Dec lazy hook: the jackknife now, only for the members the rule averages
            from abstain import switch as SW
            R = float(str(cfg["position_rule"]).lstrip("abcdefghijklmnopqrstuvwxyz") or 8.0)
            frec["_fill_jack"](SW.members(frec["fine"]["cands"], ans, frec["sig"], R))
        p = PO.position(cfg["position_rule"], _switch_model(cfg["switch_model"]), frec["fine"]["cands"], ans, frec["sig"])
        if _dist(p, ans) > 1e-6:
            ll = to_ll(*p)
            final = dict(final, lat=float(ll[0]), lon=float(ll[1]))
            info["position"] = dict(rule=cfg["position_rule"], moved_m=round(_dist(p, ans), 2))
    elif cfg.get("switch_model") and not cfg.get("position_rule") and final["status"] == "match" and final.get("why") in SWITCH_WHY:
        # abstention v4: the frame is answered from a fine match; send the member of the same place the switch model predicts most precise
        from abstain import switch as SW
        c, gain = SW.pick(_switch_model(cfg["switch_model"]), frec["fine"]["cands"], to_xy(final["lat"], final["lon"]), frec["sig"])
        if c is not None:
            ll = to_ll(*c["pos"])
            final = dict(final, lat=float(ll[0]), lon=float(ll[1]))
            info["switch"] = dict(gain=round(float(gain), 3), inliers=int(c["inliers"]), stage=c.get("stage"), rank=c.get("rank"))
    lap("position")
    return final, info


def fit_answer_z(recs, points=None):
    """Threshold for answer_z_min from logged records (fine.answer_z on answered frames): the cut that maximises the points of the answers
    that would be dropped being NOT sent, i.e. veto z < t pays when the dropped answers lose more than they earn. -> (t, gain); t = None
    when no cut gains. recs: abstain records whose fine answer is the gate's (answer_z present)."""
    if points is None:
        from abstain.model import points
    from abstain.policy import gate
    rows = []
    for r in recs:
        d = gate(r)
        z = (r.get("fine") or {}).get("answer_z")
        if d["pos"] is None or not isinstance(z, (int, float)):
            continue
        rows.append((float(z), points(math.hypot(*d["pos"]), r["sig"])))
    best, t = 0, None
    for cut in sorted({z for z, _ in rows}):
        gain = -sum(p for z, p in rows if z < cut)          # dropping an answer removes its points
        if gain > best:
            best, t = gain, cut
    return t, best
