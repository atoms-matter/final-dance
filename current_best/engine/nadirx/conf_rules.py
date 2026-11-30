"""Confidence rules after fine matching (13 Nov 2026; analysis and evidence in d1_local/STRATEGY_090.md).

Both rules only ADD an answer to a frame that the shipped chain leaves unanswered; every shipped answer is kept as it is.
They read only this frame's own coarse output (the ranker lists, the two token z values, Q1) and its fine candidates, all in map
coordinates. Nothing here sees the truth: no ground-truth field, no prior, no distance to the search centre.

Thresholds were chosen on records that exclude d1 (Thermal-UAV, P4 val, HyTES and out-of-reach Thermal-UAV) and were NOT tuned on d1.

ratio rescue      a candidate that passed the geometry gate with >= 8 inliers, whose place (candidates whose coarse spot is within 170 m of
                  its spot) beats the best candidate of every place more than 340 m away by at least 2.0x in log1p(inliers), with >= 2 such
                  far candidates matched -> that candidate's own position (from its homography).
coarse consensus  min(z_sweep, z_reported) >= 4.5 and >= 2 of the six non-token rankers have their top-1 within 128 m of Q1's first spot
                  -> Q1's first spot (the same position the shipped last-answer rule would send).

Candidates are the layer's candidate dicts (nadirx.abstain_rec.candidates): pos = the drone position this candidate's match gives, spot =
the Q1 spot its crop came from, inliers, ok (gate passed and a position exists). Positions may be map coordinates or any translated frame
(the logged offsets): only distances between them are used, so the decisions are identical in both.
"""
import math

LISTS = ("boq", "megaloc", "desc", "cfog_fine", "cfog_coarse", "struct")
DEFAULTS = dict(ratio_min_inliers=8, ratio_margin=2.0, ratio_min_far=2, same_m=170.0, far_m=340.0,
                consensus_z=4.5, consensus_n=2, hit_m=128.0)


def _dist(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def params(cfg=None):
    """DEFAULTS overridden by cfg keys conf_<name> (e.g. conf_ratio_margin)."""
    cfg = cfg or {}
    return {k: type(v)(cfg.get(f"conf_{k}", v)) for k, v in DEFAULTS.items()}


def ratio_rescue(cands, q1, p=None):
    """-> dict(cand, margin, far) of the chosen candidate, or None."""
    p = p or DEFAULTS
    C = []
    for c in cands or []:
        if c.get("pos") is None:
            continue
        sp = c.get("spot")
        if sp is None and q1:
            sp = q1[min(len(q1) - 1, int(c["rank"]) - 1)]
        if sp is None:
            continue
        C.append((c, sp))
    best = None
    for c, sp in C:
        inl = int(c.get("inliers") or 0)
        if not c.get("ok") or inl < p["ratio_min_inliers"]:
            continue
        same = [int(o.get("inliers") or 0) for o, s2 in C if _dist(s2, sp) <= p["same_m"]]
        far = [int(o.get("inliers") or 0) for o, s2 in C if _dist(s2, sp) > p["far_m"]]
        if len(far) < p["ratio_min_far"]:
            continue
        margin = math.log1p(max(same)) - math.log1p(max(far))
        if margin < math.log(p["ratio_margin"]):
            continue
        key = (margin, inl)
        if best is None or key > best[0]:
            best = (key, c, margin, len(far))
    return None if best is None else dict(cand=best[1], margin=round(best[2], 4), far=best[3])


def consensus(lists, z_sweep, z_reported, q1, p=None):
    """-> dict(n, z_min) if the coarse spot Q1[0] is confirmed, else None. lists: {ranker: [(x, y), ...]} best first."""
    p = p or DEFAULTS
    if not q1:
        return None
    z_min = min(float(z_sweep or 0.0), float(z_reported or 0.0))
    if z_min < p["consensus_z"]:
        return None
    n = sum(1 for k in LISTS if (lists or {}).get(k) and _dist(lists[k][0], q1[0]) <= p["hit_m"])
    return dict(n=n, z_min=round(z_min, 3)) if n >= p["consensus_n"] else None
