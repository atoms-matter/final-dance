"""Combine the rankers' answers with weighted reciprocal rank fusion (RRF).

Each ranker votes for its spots: a spot at rank r (0 = best) earns weight / (K + r + 1). Rankers disagree on the exact position, so a candidate collects
a ranker's vote from that ranker's best spot close enough to it. Close enough depends on how exact the ranker is: most give a position, so `near` is the
distance that still scores points. BoQ and MegaLoc only say which map window matches, so theirs is half a window. The candidate with the most votes wins,
and every candidate is a spot a ranker really proposed. Weights and K are the fixed values of the older fused pipeline. Nothing is fitted.
"""
import math

import numpy as np

from coarse.common import HIT_M

WEIGHTS = dict(tokens=2, desc=2, cfog_fine=1, cfog_coarse=1, struct=1)     # order matters: on a tie, the earlier ranker's position is kept
WINDOW_RANKERS = ("desc",)
K = 60
DEPTH = 10      # only a ranker's top spots vote. shortcut: picked on fake photos, where longer lists let weak agreement beat 4 rankers' first choice; set it on real photos
N_OUT = 20      # (the final pipeline passes depth 20 / n_out 30 to fuse(); audit 5 Dec: it no longer overwrites these module values)


def radii(gsd, side):
    """-> (near, wide) in metres: 8 sigma, past which an answer loses points, but at least the hit radius; and half the photo-sized window."""
    near = max(HIT_M, 8 * math.sqrt(64 + (3 * gsd) ** 2))
    return near, max(near, side / 2)


def vote_table(answers, near, wide=None, weights=WEIGHTS, k=K, depth=None):
    """Every candidate spot and its votes. -> (spots (n, 2), votes (n,), {ranker: rank of its spot that votes for each candidate, -1 = none},
    most votes possible). Positions can be offsets from any fixed point: only distances count."""
    depth = DEPTH if depth is None else int(depth)
    lists = [(n, w, np.asarray(answers[n][:depth], dtype=float)) for n, w in weights.items() if len(answers.get(n, ()))]
    if not lists:
        return np.zeros((0, 2)), np.zeros(0), {}, 0.0
    spots = np.concatenate([a for _, _, a in lists])
    votes, who = np.zeros(len(spots)), {}
    for n, w, a in lists:
        close = np.hypot(*(spots[:, None] - a[None]).transpose(2, 0, 1)) <= (wide or near if n in WINDOW_RANKERS else near)
        votes += np.where(close.any(1), w / (k + close.argmax(1) + 1), 0.0)
        who[n] = np.where(close.any(1), close.argmax(1), -1)
    return spots, votes, who, sum(w / (k + 1) for _, w, _ in lists)


def fuse(answers, near, wide=None, weights=WEIGHTS, k=K, depth=None, n_out=None):
    """answers: {ranker: spots best first}. -> (fused spots best first, confidence: the winner's share of the most votes possible).
    depth / n_out: None = the module's DEPTH / N_OUT."""
    n_out = N_OUT if n_out is None else int(n_out)
    spots, votes, _, top = vote_table(answers, near, wide, weights, k, depth)
    if not len(spots):
        return [], -1e9
    out = []
    for i in np.argsort(-votes, kind="stable"):
        if all(np.hypot(*(spots[i] - p)) > near for p in out):
            out.append(spots[i])
            if len(out) == n_out:
                break
    return [(float(x), float(y)) for x, y in out], float(votes.max() / top)
