"""Switch (abstention v4): on a frame that is already answered from a fine match, send a more precise member of the SAME place.

The gate sends the member with the most inliers. Inliers say "this is the place", not "this homography is precise": on the fit records the
most precise member is often one whose match is stable under refitting (jack_m), sits near its crop's centre (move_m), and has a homography
close to identity (the photo is rendered at the metadata's scale and heading) with wide inlier coverage. A small monotone tree model predicts
each member's error in sigma from those five signals; the answer moves only when another member is predicted better by `margin` sigma.

It never answers a frame that was unanswered and never declines one, so false accepts cannot change; members are within `radius` sigma of
the current answer. Pure python at run time (the model is a JSON of trees, exported by tools/fit_switch.py); no numpy, no sklearn.
"""
import json
import math

FEATS = ("jack", "jack_missing", "move", "rot", "hull", "scale")
MONO = (1, 0, 1, 1, -1, 1)           # predicted error can only rise with instability, off-centre, rotation, scale error; fall with coverage
MIN_INL = 12


def feats(c, sig):
    j = c.get("jack_m")
    return [min(float(j) / sig, 8.0) if j is not None else 0.0, float(j is None), min(float(c.get("move_m") or 0.0) / sig, 20.0),
            min(abs(float(c.get("h_rot") or 0.0)), 15.0) / 15.0, float(c.get("hull") or c.get("spread") or 0.0),
            min(abs(math.log(float(c.get("h_scale") or 1.0))), 0.3)]


def load(path):
    with open(path) as fh:
        return json.load(fh)


def predict(model, x):
    """Predicted error / sigma. model["trees"]: lists of nodes [feature, threshold, left, right, value, is_leaf]."""
    y = model["base"]
    for t in model["trees"]:
        n = t[0]
        while not n[5]:
            n = t[n[2]] if x[n[0]] <= n[1] else t[n[3]]
        y += n[4]
    return y


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def members(cands, ans_xy, sig, radius):
    return [c for c in cands if c.get("ok") and c.get("pos") is not None and int(c.get("inliers") or 0) >= MIN_INL
            and _d(c["pos"], ans_xy) <= radius * sig]


def pick(model, cands, ans_xy, sig, same_m=2.0):
    """-> (candidate to send instead, predicted gain in sigma), or (None, None) to keep the answer. ans_xy: the current answer (map metres)."""
    ms = members(cands, ans_xy, sig, float(model.get("radius", 8.0)))
    cur = [c for c in ms if _d(c["pos"], ans_xy) <= same_m]
    if not cur or len(ms) < 2:
        return None, None
    p_cur = min(predict(model, feats(c, sig)) for c in cur)
    best = min(ms, key=lambda c: predict(model, feats(c, sig)))
    gain = p_cur - predict(model, feats(best, sig))
    if gain < float(model.get("margin", 0.3)) or _d(best["pos"], ans_xy) <= same_m:
        return None, None
    return best, gain
