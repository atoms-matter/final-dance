import math

import numpy as np

from coarse.common import HIT_M

WEIGHTS = dict(tokens=2, desc=2, cfog_fine=1, cfog_coarse=1, struct=1)
WINDOW_RANKERS = ("desc",)
K = 60
DEPTH = 10
N_OUT = 20


def radii(gsd, side):
    near = max(HIT_M, 8 * math.sqrt(64 + (3 * gsd) ** 2))
    return near, max(near, side / 2)


def vote_table(answers, near, wide=None, weights=WEIGHTS, k=K):
    lists = [(n, w, np.asarray(answers[n][:DEPTH], dtype=float)) for n, w in weights.items() if len(answers.get(n, ()))]
    if not lists:
        return np.zeros((0, 2)), np.zeros(0), {}, 0.0
    spots = np.concatenate([a for _, _, a in lists])
    votes, who = np.zeros(len(spots)), {}
    for n, w, a in lists:
        close = np.hypot(*(spots[:, None] - a[None]).transpose(2, 0, 1)) <= (wide or near if n in WINDOW_RANKERS else near)
        votes += np.where(close.any(1), w / (k + close.argmax(1) + 1), 0.0)
        who[n] = np.where(close.any(1), close.argmax(1), -1)
    return spots, votes, who, sum(w / (k + 1) for _, w, _ in lists)


def fuse(answers, near, wide=None, weights=WEIGHTS, k=K):
    spots, votes, _, top = vote_table(answers, near, wide, weights, k)
    if not len(spots):
        return [], -1e9
    out = []
    for i in np.argsort(-votes, kind="stable"):
        if all(np.hypot(*(spots[i] - p)) > near for p in out):
            out.append(spots[i])
            if len(out) == N_OUT:
                break
    return [(float(x), float(y)) for x, y in out], float(votes.max() / top)
