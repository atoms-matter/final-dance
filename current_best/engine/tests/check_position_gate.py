"""2 Dec self-check: ivw4 behind position_min_alt, with the lazy jackknife (nadirx/final_rules.py, frec["_fill_jack"]). CPU only.

  python tests/check_position_gate.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nadirx import final_rules as FR  # noqa: E402

SIG = 10.0


def frec(h):
    # answer member at (0, 0); one more member 15 m away (within 4 sigma); one far candidate 200 m away (outside)
    cands = [dict(ok=True, pos=[0.0, 0.0], inliers=60, hull=0.3, h_scale=1.0, h_rot=0.0, move_m=5.0, _ll=(0, 0)),
             dict(ok=True, pos=[15.0, 0.0], inliers=40, hull=0.5, h_scale=1.0, h_rot=0.0, move_m=2.0, _ll=(0, 15)),
             dict(ok=True, pos=[200.0, 0.0], inliers=30, hull=0.2, h_scale=1.0, h_rot=0.0, move_m=2.0, _ll=(0, 200))]
    asked = []

    def fill(cs):
        asked.extend(c["_ll"] for c in cs)
        for c in cs:
            c["jack_m"] = 1.0
    return dict(sig=SIG, alt=h, height_agl_m=h, fine=dict(cands=cands, coarse_spots=[]), _fill_jack=fill), asked


cfg = dict(FR.DEFAULTS, final_rules=True, switch_model="configs/switch_v4.json", position_rule="ivw4", position_min_alt=1000)
ans = dict(status="match", lat=0.0, lon=0.0, conf=0.9, why="fine")
xy = lambda la, lo: (float(lo), float(la))
ll = lambda x, y: (float(y), float(x))

r, asked = frec(500.0)
out, info = FR.apply(cfg, ans, r, xy, ll)
assert (out["lat"], out["lon"]) == (0.0, 0.0) and "position" not in info and "switch" not in info and asked == [], (out, info, asked)

r, asked = frec(1500.0)
out, info = FR.apply(cfg, ans, r, xy, ll)
assert sorted(asked) == [(0, 0), (0, 15)], asked                       # only the members within 4 sigma, never the far candidate
assert "position" in info and 0.0 < out["lon"] < 15.0, (out, info)    # moved toward the second member, not past it

r, asked = frec(1500.0)
out, info = FR.apply(dict(cfg, position_min_alt=None), ans, r, xy, ll)
assert "position" in info, info                                       # unset -> every height, as before
print("check_position_gate ok")
