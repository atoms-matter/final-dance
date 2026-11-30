"""Position of an answered place (abstention v5): which point of the answered place to send. Pure python, no numpy.

The gate sends its member with the most inliers; the v4 switch sends the member its model predicts most precise. Members of one place
(geometry ok, >= 12 inliers, within R sigma of the answer, as abstain/switch.members) are several estimates of the same position, so
they can also be averaged:
  wmeanR   inlier-weighted mean of the members within R sigma
  ivwR     inverse-variance mean, variance = (switch model's predicted error in sigma)^2, floored at FLOOR sigma
  switch   the v4 rule (one member, if predicted better by the model's margin)
  keep     the answer as it is
It never adds or removes an answer, so false accepts cannot change.
"""
import math

from abstain import switch as SW

FLOOR = 0.2


def _wmean(ms, w):
    s = sum(w)
    return (sum(c["pos"][0] * x for c, x in zip(ms, w)) / s, sum(c["pos"][1] * x for c, x in zip(ms, w)) / s)


def position(rule, model, cands, ans_xy, sig):
    """-> (x, y) to send for an answer at ans_xy (map metres; C1 records: offsets from the truth). rule: keep / switch / wmeanR / ivwR."""
    ans_xy = (float(ans_xy[0]), float(ans_xy[1]))
    if rule == "keep":
        return ans_xy
    if rule == "switch":
        c, _ = SW.pick(model, cands, ans_xy, sig)
        return tuple(c["pos"]) if c is not None else ans_xy
    kind, R = rule.rstrip("0123456789."), float(rule.lstrip("abcdefghijklmnopqrstuvwxyz"))
    ms = SW.members(cands, ans_xy, sig, R)
    if len(ms) < 2 or not any(SW._d(c["pos"], ans_xy) <= 2.0 for c in ms):
        return ans_xy
    if kind == "wmean":
        return _wmean(ms, [float(c["inliers"]) for c in ms])
    if kind == "ivw":
        return _wmean(ms, [1.0 / max(SW.predict(model, SW.feats(c, sig)), FLOOR) ** 2 for c in ms])
    raise ValueError(f"unknown position rule {rule}")
