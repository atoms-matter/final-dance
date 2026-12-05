"""Signals for the abstention experiments, one flat dict per photo, built only from what the pipeline knows (never the truth). Every
record keeps the raw material too (each ranker's spots, every fine candidate), so new signals can be added and replayed on old logs.

Coarse
  z_*                   each ranker's confidence; z_fused = the fused winner's share of the most votes possible
  vote_margin           (votes of fused rank 1 - votes of the best spot farther than `near` from it) / most votes possible
  hyp_*                 the heading / height search: |dyaw|, |log dscale|, whether it hit the edge of the searched range, polarity flip.
                        Large corrections mean the metadata was off or the search chose wrong; every ranker and the fine stage reuse it,
                        so coarse and fine agreeing is weaker evidence when these are large.
Fine (the answer: the policy's choice, else the ok candidate with the most inliers)
  inl1, ratio1, conf1, spread1, resid1, elong1, jack_m1, h_scale1, h_rot1, vz1
  coarse_rank1          rank of the coarse spot the answer was matched around; k_of_n = that rank / how many spots were tried
  move_sig1             how far the answer moved from that spot, in sigma; lead_sig = from the coarse first spot
  inl_rival, inl_ratio_rival, vz_rival     the best candidate farther than 8 sigma away
  rival_crop_ratio      the best window elsewhere in the answer's own crop, over its inliers
  n_agree               other candidates within 2 sigma of the answer (overlapping crops of nearby spots confirming it)
  fam_agree             method families with a top-10 spot within `near` of the answer (window rankers: half a window): token search,
                        descriptors (BoQ + MegaLoc), edges (CFOG fine, CFOG coarse, structural). The edge rankers share one kind of
                        feature, so they count once. rankers_agree counts rankers.
  timed_out, n_tried
Per candidate, for the expected-points model (cand_vector; v3 additions)
  ztok, ztok_c          the token search's z when its rank-1 spot is this candidate's place (ztok_c: the same, coarse candidates only)
  zedge                 the best edge-ranker z (CFOG fine / coarse, structural) whose rank-1 spot is this place
  agree_tf              the token search's and the fused rank-1 spots are the same place
"""
import math

import numpy as np

from abstain.policy import accepted
from coarse import fusion

FULL_V_DEPTH = 20   # nadirx.coarse.DEPTH: wRRF depth of the pipeline whose records these are (was fusion.DEPTH, which read 10 or 20
                    # depending on whether nadirx.coarse.wrrf had run in the process; audit 5 Dec)

FAMILIES = dict(tokens=("searched", "reported"), desc=("desc", "boq", "megaloc"), edges=("cfog_fine", "cfog_coarse", "struct"))
RANKERS = ("searched", "desc", "boq", "megaloc", "cfog_fine", "cfog_coarse", "struct")
HYP_EDGE = dict(yaw=30.0, scale=(0.87, 1.15))      # the token search's first-pass grid (coarse.rankers.dino_tokens DEFAULTS)


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _f(v):
    return None if v is None or (isinstance(v, (int, float)) and v <= -1e8) else float(v)


def coarse_features(rec):
    out = {k: _f(rec.get(k)) for k in ("z_reported", "z_searched", "z_fused", "z_desc", "z_boq", "z_megaloc", "z_cfog_fine", "z_cfog_coarse", "z_struct")}
    hyp = rec.get("hyp") or {}
    if hyp:
        out.update(hyp_z=hyp.get("z_map"), hyp_dyaw=abs(hyp["dyaw"]), hyp_dscale=abs(math.log(hyp["dscale"])),
                   hyp_edge=bool(abs(hyp["dyaw"]) >= HYP_EDGE["yaw"] or hyp["dscale"] <= HYP_EDGE["scale"][0] or hyp["dscale"] >= HYP_EDGE["scale"][1]),
                   hyp_inverted=bool(hyp.get("inverted")))
    fine = rec.get("fine") or {}
    near, wide = fine.get("near"), fine.get("wide")
    # full_v (nadirx.coarse.wrrf) votes with `reported` in the token seat at DEPTH 20: the record says so (vote_tokens, fusion_depth)
    depth = int(rec.get("fusion_depth") or FULL_V_DEPTH)
    answers = {"tokens": rec.get("vote_tokens") or rec.get("searched") or rec.get("reported") or []}
    answers.update({k: rec[k] for k in ("desc", "cfog_fine", "cfog_coarse", "struct") if rec.get(k)})
    answers = {k: list(v)[:depth] for k, v in answers.items()}
    if near and len(answers) > 1:
        spots, votes, _, top = fusion.vote_table(answers, near, wide, depth=depth)
        if len(spots):
            i = int(np.argmax(votes))
            other = [v for s, v in zip(spots, votes) if _d(s, spots[i]) > near]
            out["vote_margin"] = float((votes[i] - max(other + [0.0])) / top)
    return out


def support(rec, pos, near, wide):
    """{ranker: rank of its first top-DEPTH spot within reach of pos, or None} (DEPTH: the record's fusion_depth, else FULL_V_DEPTH)."""
    out, depth = {}, int(rec.get("fusion_depth") or FULL_V_DEPTH)
    for r in RANKERS:
        spots = rec.get(r) or []
        reach = (wide or near) if r in fusion.WINDOW_RANKERS + ("boq", "megaloc") else near
        out[r] = next((k for k, s in enumerate(spots[:depth]) if _d(s, pos) <= reach), None)
    return out


# ---------------------------------------------------------------- per-candidate signals for the expected-points model (abstain.model)
# Everything here uses distances between positions only, so the same code runs on records (truth offsets) and live (map coordinates).

WIN_AREA = 640 * 480            # a MINIMA window in crop px (fine.minima EDM_W x EDM_H)
NFA_EPS = 3.0                   # RANSAC inlier threshold (px), fine.minima.fit
CAND_RIVAL_SIG, AGREE_SIG = 8.0, 2.0
STAGE_LATE, STAGE_RETRY = ("fallback", "centre"), ("two_pass", "regsd")


def log_nfa(n, k):
    """a-contrario significance of k RANSAC inliers among n matches (Moisan & Stival; ORSA, IPOL 2012): log of the expected number of
    homographies this good from random matches. Very negative = not chance. 0 when there is nothing to test."""
    if n is None or k is None or k < 5 or n < k:
        return 0.0
    lc = lambda a, b: math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)
    alpha = math.pi * NFA_EPS ** 2 / WIN_AREA
    return math.log(n - 4) + lc(n, k) + lc(k, 4) + (k - 4) * math.log(alpha)


def query_quality(path):
    """(contrast, valid fraction) of the native photo as stored (Nadir's abstention model uses the same two): contrast = p99 - p1 of the
    valid raw counts; valid = share of pixels that are neither 0 nor the dtype's maximum (dead or saturated). (nan, 0) if unreadable."""
    import cv2
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return float("nan"), 0.0
    if raw.ndim == 3:
        raw = raw[..., 0]
    top = np.iinfo(raw.dtype).max if np.issubdtype(raw.dtype, np.integer) else np.inf
    valid = (raw > 0) & (raw < top)
    lo, hi = np.percentile(raw[valid] if valid.any() else raw, (1, 99))
    return float(hi - lo), float(valid.mean())


def context(rec, early_exit=60):
    """What the candidate model needs from the frame, from a record or from the live pseudo-record run_hytes builds before the fine stage."""
    fine = rec.get("fine") or {}
    cf = coarse_features(rec)
    hyp = rec.get("hyp") or {}
    sig = rec.get("sig") or fine.get("sig") or 10.0
    near = fine.get("near") or max(128.0, 8 * sig)
    # the token search's own answer and confidence (run_hytes: tokens = searched, else reported). best-ship found this z separates right
    # from wrong coarse answers (z >= 5 on A1low: 0 wrong; hard negatives peak at 4.3), and the fused vote share zf does not carry it.
    tok = (rec.get("searched") or rec.get("reported") or [None])[0]
    ztok = cf.get("z_searched") if rec.get("searched") else cf.get("z_reported")
    coarse = (fine.get("coarse_spots") or [None])[0]
    # full_v: the reported-metadata rank 1 (decided 9 Nov: an extra candidate) and the fallback layer's 86-version search (its own signals)
    rep, s86 = (rec.get("reported") or [None])[0], (rec.get("search86") or [None])[0]
    h86 = rec.get("hyp86") or {}
    return dict(rec=rec, sig=sig, near=near, wide=fine.get("wide"), alt=float(rec.get("alt") or 300.0),
                rep=rep, zrep=cf.get("z_reported"), s86=s86, z86=_f(rec.get("z_search86")),
                hyp86=abs(h86.get("dyaw", 0.0)) / 30.0 + abs(math.log(h86.get("dscale", 1.0) or 1.0)) / 0.14,
                z_fused=cf.get("z_fused"), vote_margin=cf.get("vote_margin"),
                q_contrast=rec.get("q_contrast"), q_valid=rec.get("q_valid"),
                hyp_dyaw=abs(hyp.get("dyaw", 0.0)), hyp_dscale=abs(math.log(hyp.get("dscale", 1.0) or 1.0)),
                coarse=coarse, tok=tok, ztok=ztok, z_edge={r: cf.get(f"z_{r}") for r in FAMILIES["edges"]},
                agree_tf=float(coarse is not None and tok is not None and _d(coarse, tok) <= near), early_exit=early_exit)


def eligible(cands):
    return [c for c in cands if c.get("ok") and c.get("pos") is not None]


def _coarse(p, src):
    return dict(rank=1, stage="coarse", src=src, pos=list(p), spot=list(p), ok=True, inliers=0, raw=0, ratio=0.0, conf=0.0)


def coarse_cands(ctx):
    """The coarse stage's first spots as answers of their own (no fine match): at high altitude sigma is large and they can earn points.
    The fine stage's source (fused, else tokens) first, then the token search's rank 1 if it is a different place (more than `near` away),
    so the data decide between fusion and the token search instead of a fixed choice."""
    out = [] if ctx["coarse"] is None else [_coarse(ctx["coarse"], "source")]
    if ctx.get("tok") is not None and not ctx.get("agree_tf") and (ctx["coarse"] is None or _d(ctx["tok"], ctx["coarse"]) > ctx["near"]):
        out.append(_coarse(ctx["tok"], "tokens"))
    # then the reported rank 1 and the 86-version search's spot, each only where no earlier coarse candidate already is
    for key, src in (("rep", "reported"), ("s86", "search86")):
        p = ctx.get(key)
        if p is not None and all(_d(p, o["pos"]) > ctx["near"] for o in out):
            out.append(_coarse(p, src))
    return out


def coarse_cand(ctx):
    cs = coarse_cands(ctx)
    return cs[0] if cs else None


def _zat(z, spot, p, near):
    """A ranker's confidence z if its rank-1 spot is within `near` of p, else 0; clipped to [0, 20] (missing / -1e9 = 0)."""
    z = _f(z)
    if z is None or spot is None or _d(spot, p) > near:
        return 0.0
    return float(min(max(z, 0.0), 20.0))


def windows_upto(c, early_exit):
    """The candidate's windows that ran before a runtime early exit at `early_exit` inliers (all of them when it is 0)."""
    ws = sorted(c.get("wins") or [], key=lambda w: w[0])
    if early_exit:
        hit = next((w[0] for w in ws if w[1] >= early_exit), None)
        if hit is not None:
            ws = [w for w in ws if w[0] <= hit]
    return ws


def cand_vector(c, cands, ctx):
    """Named, finite signals of one candidate (a fine candidate or coarse_cand). The model picks among them."""
    sig, p, inl = ctx["sig"], c["pos"], int(c.get("inliers") or 0)
    is_coarse = c.get("stage") == "coarse"
    li = math.log1p(inl)
    others = [o for o in eligible(cands) if o is not c]
    far = [o["inliers"] for o in others if _d(o["pos"], p) > CAND_RIVAL_SIG * sig]
    agree = [o for o in others if _d(o["pos"], p) <= AGREE_SIG * sig]
    wa, wr = 0, 0
    if not is_coarse and c.get("wins"):
        own = (p[0] - c["spot"][0], p[1] - c["spot"][1])
        ws = windows_upto(c, ctx["early_exit"])
        near_w = [w for w in ws if w[1] >= 8 and math.hypot(w[2] - own[0], w[3] - own[1]) <= AGREE_SIG * sig]
        wa = max(len(near_w) - 1, 0)                     # the best window itself is one of them
        wr = max([w[1] for w in ws if math.hypot(w[2] - own[0], w[3] - own[1]) > CAND_RIVAL_SIG * sig] + [0])
    rec = ctx["rec"]
    fine = rec.get("fine") or {}
    sup = support(rec, p, ctx["near"], ctx["wide"])
    fam = sum(any(sup.get(r) is not None for r in rs) for rs in FAMILIES.values())
    jack = c.get("jack_m")
    lalt = math.log(max(ctx["alt"], 50.0) / 300.0)
    v = dict(
        li=li, ratio=float(c.get("ratio") or 0.0), conf=float(c.get("conf") or 0.0),
        nfa=-log_nfa(c.get("raw"), inl) / 100.0,
        rival=math.log1p(max(far + [0])) - li,
        rcrop=(math.log1p(wr) - li) if not is_coarse else 0.0,
        wagree=float(min(wa, 6)), nagree=float(min(len(agree), 5)),
        spread=float(c.get("spread") or 0.0), elong=float(c.get("elong") or 0.0),
        jack=math.log1p((jack if jack is not None else 5 * sig) / sig) if not is_coarse else 0.0,
        zf=float(ctx["z_fused"] or 0.0), vmargin=float(ctx["vote_margin"] or 0.0), fam=float(fam),
        lrank=math.log(max(int(c.get("rank") or 1), 1)),
        move=math.log1p((c.get("move_m") or 0.0) / sig) if not is_coarse else 0.0,
        late=float(c.get("stage") in STAGE_LATE), retry=float(c.get("stage") in STAGE_RETRY),
        lalt=lalt, coarse=float(is_coarse), coarse_lalt=float(is_coarse) * lalt,
        hyp=ctx["hyp_dyaw"] / 30.0 + ctx["hyp_dscale"] / 0.14,
        timed=float(bool(fine.get("timed_out"))),
        # borrowed from Nadir's fine-matching abstention model (atoms-matter/fine-matching, branch abstention); a missing value is 0
        res90=math.log1p(c.get("res_p90") or 0.0) if not is_coarse else 0.0,        # the inliers' worst-case fit residual
        magsac=float(c.get("magsac") or 0.0) if not is_coarse else 0.0,             # MAGSAC-style support over all matches
        istwo=float(c.get("stage") == "two_pass"),
        tpgain=float(c.get("tp_gain") or 0.0),                                      # inlier gain of the second look at a near miss
        tpshift=math.log1p((c.get("tp_shift_m") or 0.0) / sig),                     # how far the second look moved the place
        lcontrast=math.log1p(max(ctx.get("q_contrast") or 0.0, 0.0)) / 10.0 if ctx.get("q_contrast") == ctx.get("q_contrast") else 0.0,
        qvalid=float(ctx.get("q_valid") or 0.0),
        # the coarse rankers' own confidences, counted only when their rank-1 spot is this candidate's place (a z is about rank 1 only)
        ztok=_zat(ctx.get("ztok"), ctx.get("tok"), p, ctx["near"]),
        zedge=max([_zat(z, (rec.get(r) or [None])[0], p, ctx["near"]) for r, z in (ctx.get("z_edge") or {}).items()] + [0.0]),
        agree_tf=float(ctx.get("agree_tf") or 0.0),
    )
    v["ztok_c"] = v["ztok"] * float(is_coarse)
    v["zrep"] = _zat(ctx.get("zrep"), ctx.get("rep"), p, ctx["near"])
    # the fallback search's candidate gets its own flag, z and heading change; 0 on every other candidate, so "the search ran" is no signal
    s86 = c.get("src") == "search86"
    v["s86"], v["z86"] = float(s86), (min(max(ctx.get("z86") or 0.0, 0.0), 20.0) if s86 else 0.0)
    if s86:
        v["hyp"] = ctx.get("hyp86") or 0.0
    vz = c.get("vz")
    if vz is not None and not is_coarse:
        rv = [o["vz"] for o in others if o.get("vz") is not None and _d(o["pos"], p) > CAND_RIVAL_SIG * sig]
        v["vz"] = float(vz)
        v["vz_gap"] = float(vz - max(rv)) if rv else float(vz)
    return v


def features(rec, decision=None):
    out = dict(alt=rec.get("alt"), gsd=rec.get("gsd"), negative=bool(rec.get("negative") or (rec.get("fine") or {}).get("impostor")))
    out.update(coarse_features(rec))
    fine = rec.get("fine")
    if not fine:
        return out
    cands = fine["cands"]
    sig = rec.get("sig") or fine.get("sig") or 10.0
    ok = [c for c in cands if c["ok"] and c["pos"] is not None]
    out.update(n_cands=len(cands), n_ok=len(ok), n_accepted=sum(accepted(c, None, rec) for c in cands), t_fine=fine.get("t_fine"),
               timed_out=fine.get("timed_out"), n_tried=len(fine.get("ranks_tried") or []), n_spots=fine.get("n_spots"))
    best = max(ok, key=lambda c: c["inliers"]) if ok else None
    if decision and decision.get("i") is not None:
        best = cands[decision["i"]]
    if best is None:
        out["inl1"] = max([c["inliers"] for c in cands] + [0])
        return out
    p = best["pos"]
    rival = [c for c in ok if _d(c["pos"], p) > 8 * sig]
    near_c = [c for c in ok if c is not best and _d(c["pos"], p) <= 2 * sig]
    vz = [c["vz"] for c in rival if c.get("vz") is not None]
    lead = (fine.get("coarse_spots") or [None])[0]
    sup = support(rec, p, fine.get("near") or 128.0, fine.get("wide"))
    fams = sum(any(sup.get(r) is not None for r in rs) for rs in FAMILIES.values())
    inl_r = max([c["inliers"] for c in rival] + [0])
    out.update(inl1=best["inliers"], ratio1=best["ratio"], conf1=best["conf"], spread1=best.get("spread"), resid1=best.get("resid"),
               elong1=best.get("elong"), jack_m1=best.get("jack_m"), h_scale1=best.get("h_scale"), h_rot1=best.get("h_rot"), vz1=best.get("vz"),
               stage1=best["stage"], coarse_rank1=best["rank"], k_of_n=best["rank"] / max(out["n_tried"], 1),
               move_sig1=best.get("move_m", 0.0) / sig, lead_sig=_d(p, lead) / sig if lead else None,
               inl_rival=inl_r, inl_ratio_rival=inl_r / max(best["inliers"], 1), vz_rival=max(vz) if vz else None,
               rival_crop_ratio=(best.get("rival_crop") or 0) / max(best["inliers"], 1),
               n_agree=len(near_c), fam_agree=fams, rankers_agree=sum(v is not None for v in sup.values()))
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in out.items()}
