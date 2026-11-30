"""Hard negatives made from a log that already exists, with no new run.

Idea from Nadir's fine-matching abstention work (atoms-matter/fine-matching, branch abstention, "neg" windows): take a real photo and remove
from the search every place within reach of the truth, so that whatever the pipeline answers is wrong. The impostors that remain are the
look-alikes of the same neighbourhood, which is the failure that matters, and a harder test than moving the whole prior far away
(run_hytes.py --negative, which only tests impostors from a different area).

Here it is done on the records, not by rerunning: a record holds every candidate the fine stage matched and every coarse spot, as offsets
from the truth. A negative is the same record with every coarse spot and every candidate (by its spot or its position) inside

    R = footprint diagonal + 8 sigma   of the truth

removed, the coarse lists and ranks renumbered as if those spots had never been found. Everything left is more than 8 sigma from the truth
(R > 8 sigma), so it is wrong by definition and abstain.model.label scores it so.

Limits: the coarse confidences (z_fused and the others) are kept as they were, although with the true spot gone they would be lower, so the
negatives are harder than real ones for anything that reads them; and a candidate that was matched around a removed spot is gone with it,
although in a real run its crop would have been cut around the next spot instead. Both make the test strict, not lenient.
"""
import copy
import math

SPOT_LISTS = ("reported", "searched", "fused", "desc", "boq", "megaloc", "cfog_fine", "cfog_coarse", "struct")


def reach_m(rec, extra_sigma=8.0):
    """footprint diagonal + extra_sigma x sigma (m); the footprint is the matched photo's size at the matching ground size."""
    fine = rec.get("fine") or {}
    sig = rec.get("sig") or fine.get("sig") or 10.0
    qs, g = fine.get("qshape"), fine.get("g")
    diag = math.hypot(qs[0], qs[1]) * g if qs and g else 0.0
    return diag + extra_sigma * sig


def hard_negative(rec, extra_sigma=8.0):
    """A copy of one fine record with the neighbourhood of the truth removed (see the module doc); flagged negative and hard_neg."""
    R = reach_m(rec, extra_sigma)
    near = lambda p: p is not None and math.hypot(p[0], p[1]) <= R
    out = copy.deepcopy(rec)
    for k in SPOT_LISTS:
        if out.get(k):
            out[k] = [s for s in out[k] if not near(s)]
    fine = out["fine"]
    old = fine.get("coarse_spots") or []
    new = [s for s in old if not near(s)]
    fine["coarse_spots"] = new
    def rank_of(p):          # new rank of the coarse spot a candidate was matched around (offsets are rounded twice: match within 1 m)
        d = [math.hypot(p[0] - s[0], p[1] - s[1]) for s in new]
        return int(min(range(len(d)), key=d.__getitem__)) + 1 if d and min(d) < 1.0 else None

    cands = []
    for c in fine.get("cands") or []:
        if near(c.get("spot")) or near(c.get("pos")):
            continue
        k = rank_of(c["spot"]) if c.get("spot") else None
        if k is not None:
            c["rank"] = k
        cands.append(c)
    fine["cands"] = cands
    fine["impostor"] = True
    fine["n_spots"] = len(new)
    for k in ("decision", "features"):
        out.pop(k, None)
    out["negative"] = True
    out["hard_neg"] = True
    return out


def hard_negatives(recs, extra_sigma=8.0):
    """One hard negative per positive record (negative records are skipped: they have no truth in the circle to remove)."""
    return [hard_negative(r, extra_sigma) for r in recs if not (r.get("negative") or (r.get("fine") or {}).get("impostor"))]
