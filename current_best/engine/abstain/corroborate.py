"""Corroboration rescue: answer a frame the gate left unanswered only when independent sources agree on one place.

Frozen 13 Nov 2026 before the first held-out evaluation (design in docs/place-rescue.md §2a; evidence in 05_logs/).

Score of a place, all of it from values the coarse and fine stages already log:

    score = sum over 6 rankers of exp(-0.5 * (d / rad)^2)     d = distance from the ranker's top spot to the place
          + LOOK_W * min(looks - 1, LOOK_CAP)                 looks = distinct (rank, stage) attempts; LOOK_W = 0 since v2
    rad   = max(128 m, 8 sigma)                               the pipeline's "same place" scale (coarse.common.HIT_M)
                                                              with the scoring sigma as the floor, as fusion.radii does

The rankers are the coarse stage's six opinions, computed before the fine match existed: reported (token search on the
reported metadata), boq, megaloc, cfog_fine, cfog_coarse, struct. CFOG and structural build their canvas from the token
search's winning heading, so they are not fully independent of it; they are counted equally because half-weighting them
changed the fit-side AUC by 0.01 (05_logs/2026-11-13-06).

Decision: only where the hand gate answers nothing. Take the place with the highest score among candidates that passed the
geometry checks and have at least 12 inliers; answer it if score >= T. T is fixed on the fit side by pick_threshold: the most
contest points over every rescue, impostor frames counted as -20 (v2; v1 used "no wrong rescue" and ignored impostors).
"""
import math

import numpy as np

from abstain.place import MIN_INL, places

RANKERS = ("reported", "boq", "megaloc", "cfog_fine", "cfog_coarse", "struct")
LOOK_W = 0.0                       # weight of one extra independent look. 0 after 13 Nov: the bonus counted search effort, which
                                   # peaks where the coarse stage is least sure; on the fit side it supplied 62 % of the impostors'
                                   # score and put an impostor (14 looks, 8.36) above every true place (best 5.97).
LOOK_CAP = 3                       # if LOOK_W is ever raised: at most this many extra looks count
HIT_M, SIG8 = 128.0, 8.0           # the pipeline's "same place" floor, and the scoring sigma multiple


def radius(rec):
    return max(HIT_M, SIG8 * rec["sig"])


def score(rec, p):
    """p: a place from abstain.place.places. -> corroboration score."""
    rad = radius(rec)
    s = 0.0
    for name in RANKERS:
        lst = rec.get(name) or []
        if lst:
            d = math.hypot(lst[0][0] - p["pos"][0], lst[0][1] - p["pos"][1])
            s += math.exp(-0.5 * (d / rad) ** 2)
    looks = int(round(math.exp(p["x"][5])))
    return s + LOOK_W * min(max(looks - 1, 0), LOOK_CAP)


FAMILIES = (("reported",), ("boq", "megaloc"), ("cfog_fine", "cfog_coarse", "struct"))    # token search / global descriptors / edge rankers


def families(rec, p):
    """How many ranker families have a ranker whose top spot lies within the place radius of p (0 .. 3). From branch final-v1 (v1.1)."""
    rad = radius(rec)
    return sum(any(rec.get(k) and math.hypot(rec[k][0][0] - p["pos"][0], rec[k][0][1] - p["pos"][1]) <= rad for k in fam) for fam in FAMILIES)


def allowed(rec, p, ps, rule):
    """rule: dict(families=n, margin=m, lookalike=rho) or None (from branch final-v1, the v1.1 preset; unchanged):
      families   at least n ranker families have a top spot within the place radius of p
      margin     p's score beats the best other place more than 8 sigma away by at least m (only when there is one)
      lookalike  no place more than 8 sigma away has >= rho x p's inliers"""
    if not rule:
        return True
    far = [q for q in ps if math.hypot(q["pos"][0] - p["pos"][0], q["pos"][1] - p["pos"][1]) > SIG8 * rec["sig"]]
    if rule.get("families") and families(rec, p) < rule["families"]:
        return False
    if rule.get("margin") and far and score(rec, p) - max(score(rec, q) for q in far) < rule["margin"]:
        return False
    if rule.get("lookalike") and far and max(q["inliers"] for q in far) >= rule["lookalike"] * p["inliers"]:
        return False
    return True


def best(rec):
    """-> (place, score) with the highest score, or (None, None)."""
    ps = places(rec)
    if not ps:
        return None, None
    sc = [score(rec, p) for p in ps]
    i = int(np.argmax(sc))
    return ps[i], sc[i]


def decide(rec, base, t):
    """base: the hand gate. Keeps every gate answer; adds one where the gate has none and the score reaches t."""
    d = base(rec)
    if d["pos"] is not None:
        return dict(d, rescue=False, score=None)
    p, s = best(rec)
    if p is None or s < t:
        return dict(d, rescue=False, score=s)
    return dict(i=None, rule="corroborate", pos=p["pos"], rescue=True, score=s)


def pick_threshold(recs, base, sig8=None):
    """Best score to rescue at, on the fit side, by points. Impostor frames (off-target: every answer is wrong) must be in recs:
    they are the failure the rule is scored on, and the first version of this function wrongly dropped them.
    For each candidate threshold: sum the contest points of every rescue (a rescue on an impostor frame is -20). Ties go to the
    higher threshold (fewer rescues). -> (t, curve) where curve = [(t, points, rescues, right, wrong)]. """
    rows = []                                   # (score, points if rescued)
    for r in recs:
        if base(r)["pos"] is not None:
            continue
        p, s = best(r)
        if p is None:
            continue
        neg = bool(r.get("negative") or r["fine"].get("impostor"))
        if neg:
            rows.append((s, -20.0, False))
        else:
            err = math.hypot(*p["pos"])
            pts = next((q for k, q in ((1, 10), (2, 6), (4, 3), (8, 0)) if err <= k * r["sig"]), -20.0)
            rows.append((s, pts, err <= 8 * r["sig"]))
    if not rows:
        return float("inf"), []
    curve, best_t = [], (float("inf"), 0.0)       # no rescue unless some threshold earns points (it used to pick the lowest t when every rescue lost)
    for t in sorted({s for s, _, _ in rows}):
        hit = [(pts, ok) for s, pts, ok in rows if s >= t]
        pts = sum(p for p, _ in hit)
        good, bad = sum(ok for _, ok in hit), sum((not ok) for _, ok in hit)
        curve.append((t, pts, len(hit), good, bad))
        if pts > best_t[1] or (pts == best_t[1] and best_t[1] > 0 and t > best_t[0]):
            best_t = (t, pts)
    return best_t[0], curve
