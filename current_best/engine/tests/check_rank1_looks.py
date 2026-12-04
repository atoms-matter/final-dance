"""Self-check of the IDEA-523 coarse options on synthetic spots (no map, no models):
- rank1_fusion_below_z: off by default (Q1 as before); when z_sweep is below it, wRRF #1 takes slot 1 and the sweep's first spot slot 2;
  at or above it, Q1 is unchanged.
- looks_dirs: default E/N/W/S looks as before; diagonals are normalised to looks_m (113.1 m per axis at 160 m); with looks "tail" the
  top 5 stay the Q1 top 5 and the 4 looks sit at ranks 6-9.
- looks_top_z (hybrid): off by default; when z_sweep is at or above it, Q1 is rank 1 + its 4 looks (5 spots); below it, unchanged.

  python tests/check_rank1_looks.py      -> "check_rank1_looks ok"
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nadirx.coarse import add_looks, pick, q1, wrrf  # noqa: E402

DIAG = [[1, 1], [-1, -1], [-1, 1], [1, -1]]
sweep = [(5000.0, 5000.0), (9000.0, 1000.0)]
reported = [(1000.0 * i, 0.0) for i in range(1, 31)]
answers = {"cfog_fine": [(1000.0 * i, 0.0) for i in range(1, 31)], "cfog_coarse": [(1000.0 * i, 300.0) for i in range(1, 31)],
           "struct": [(1000.0 * i, 0.0) for i in range(30, 0, -1)], "desc": []}
gsd, side = 0.1, 512.0
W = wrrf(answers, reported, gsd, side)

old = pick([(pick([(sweep, 1), (W, 4)]), 5), (W, 30)], 30)                     # Q1 before the change
assert q1(sweep, reported, answers, gsd, side) == old
assert q1(sweep, reported, answers, gsd, side, 3.0, None) == old              # option off
assert q1(sweep, reported, answers, gsd, side, 4.0, 4.0) == old               # z at the gate: unchanged
f = q1(sweep, reported, answers, gsd, side, 3.9, 4.0)
assert tuple(f[0]) == tuple(W[0]) and tuple(f[1]) == sweep[0], f[:2]          # fusion-first: wRRF #1, then the sweep's first spot only
assert sweep[1] not in f[:5]

x, y = f[0]
assert add_looks(f, "top")[:4] == [f[0], (x + 160.0, y), (x, y + 160.0), f[1]]  # shipped looks unchanged
t = add_looks(f, "tail", 160.0, DIAG)
assert t[:5] == f[:5] and t[9] == f[5] and len(t) == 30
assert [(round(e - x, 1), round(n - y, 1)) for e, n in t[5:9]] == [(113.1, 113.1), (-113.1, -113.1), (-113.1, 113.1), (113.1, -113.1)]
assert add_looks(f, "tail", 160.0, DIAG, 9.0, None) == t                      # looks_top_z off: unchanged
assert add_looks(f, "tail", 160.0, DIAG, 6.0, 6.1) == t                       # below the bar: unchanged
h = add_looks(f, "tail", 160.0, DIAG, 6.1, 6.1)                               # at the bar: rank 1 + its 4 looks only
assert h == [f[0], *t[5:9]] and len(h) == 5, h
assert add_looks(f, "tail", 160.0, DIAG, None, 6.1) == t                      # no z (no coarse answer): unchanged
print("check_rank1_looks ok")
