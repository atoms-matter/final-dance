"""2 Dec self-check: deferred positions (cfg abstain_hook_defer, nadirx/pipeline.py Pipeline._fill_positions). CPU only, no models.

  python tests/check_defer_positions.py
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nadirx.pipeline import Pipeline  # noqa: E402


class Fine:
    def __init__(self):
        self.asked = []

    def position_of(self, sid):
        self.asked.append(sid)
        return (10.0 + sid, 70.0 + sid)


def run(cfg, status, h):
    p = types.SimpleNamespace(cfg=cfg, fine=Fine())
    cands = [dict(_sid=0, ok=True, inliers=60), dict(_sid=1, ok=True, inliers=8), dict(_sid=2, ok=False, inliers=40), dict(_sid=3, ok=True, inliers=20)]
    out = dict(debug=dict(candidates=cands, two_pass=dict(_sid=4, ok=True, second=30)))
    Pipeline._fill_positions(p, out, dict(status=status), dict(height_agl_m=h), dict(alt=h))
    return sorted(p.fine.asked), cands


ivw = dict(abstain_hook_defer=True, switch_model="configs/switch_v4.json", position_rule="ivw4", position_min_alt=1000)
e21 = dict(abstain_hook_defer=True, final_rules=True, corro_safe=True)

asked, cands = run(e21, "no_match", 300.0)
assert asked == [0, 1, 2, 3, 4], asked                     # unanswered: every candidate (rescue + ratio read them all)
assert cands[1]["lat"] == 11.0 and cands[1]["lon"] == 71.0, cands[1]
assert run(e21, "match", 300.0)[0] == [], "rescue-only, answered: nothing to solve"
assert run(ivw, "match", 500.0)[0] == [], "ivw4 below position_min_alt, answered: nothing to solve"
assert run(ivw, "match", 1500.0)[0] == [0, 3, 4], "ivw4 at or above position_min_alt: only usable candidates (ok, >= 12 inliers)"
assert run(dict(ivw, position_min_alt=None), "match", 500.0)[0] == [0, 3, 4], "ivw4 without the height gate: usable candidates at any height"
print("check_defer_positions ok")
