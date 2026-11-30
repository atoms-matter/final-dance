"""Self-check of abstain/position.py and the v5 position step in nadirx/final_rules.py on hand-made records (pure python).
   python tests/check_position.py"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from abstain import position as PO  # noqa: E402
from nadirx import final_rules as FR  # noqa: E402

SIG = 10.0
# one stump on feature 0 (jack / sigma): stable members predicted at 0.5 sigma, unstable at 1.0
MODEL = dict(base=0.0, trees=[[[0, 1.0, 1, 2, 0.0, False], [0, 0.0, 0, 0, 0.5, True], [0, 0.0, 0, 0, 1.0, True]]], margin=0.3, radius=4.0)


def cand(pos, inl, jack, ok=True):
    return dict(rank=1, stage="top5", look=None, inliers=inl, ok=ok, pos=list(pos), spot=list(pos), jack_m=jack, move_m=0.0, h_rot=0.0, h_scale=1.0,
                hull=0.2, vz=None)


def close(p, q):
    return abs(p[0] - q[0]) < 1e-9 and abs(p[1] - q[1]) < 1e-9


def main():
    a, b = cand((0.0, 0.0), 60, 30.0), cand((10.0, 0.0), 20, 2.0)        # a: unstable (1.0 sigma), b: stable (0.5 sigma)
    # inverse variance: weights 1 and 4 -> 4/5 of the way to b
    assert close(PO.position("ivw4", MODEL, [a, b], (0.0, 0.0), SIG), (8.0, 0.0))
    assert close(PO.position("wmean4", MODEL, [a, b], (0.0, 0.0), SIG), (2.5, 0.0))
    assert close(PO.position("keep", MODEL, [a, b], (0.0, 0.0), SIG), (0.0, 0.0))
    assert close(PO.position("ivw4", MODEL, [a], (0.0, 0.0), SIG), (0.0, 0.0)), "one member: keep"
    assert close(PO.position("ivw4", MODEL, [a, cand((45.0, 0.0), 20, 2.0)], (0.0, 0.0), SIG), (0.0, 0.0)), "beyond 4 sigma is not a member"
    assert close(PO.position("ivw4", MODEL, [a, cand((10.0, 0.0), 11, 2.0)], (0.0, 0.0), SIG), (0.0, 0.0)), "under 12 inliers never counts"
    assert close(PO.position("ivw4", MODEL, [a, cand((10.0, 0.0), 20, 2.0, ok=False)], (0.0, 0.0), SIG), (0.0, 0.0)), "geometry gate failed"
    assert close(PO.position("ivw4", MODEL, [b, cand((12.0, 0.0), 20, 2.0)], (500.0, 0.0), SIG), (500.0, 0.0)), "coarse answer: keep"
    assert close(PO.position("ivw2", MODEL, [a, b, cand((30.0, 0.0), 20, 2.0)], (0.0, 0.0), SIG), (8.0, 0.0)), "ivw2: 2 sigma radius"
    # the shipped model gives positive weights for any member
    m = json.load(open(os.path.join(ROOT, "configs", "switch_v4.json")))
    p = PO.position("ivw4", m, [a, b], (0.0, 0.0), SIG)
    assert 0.0 < p[0] < 10.0 and p[1] == 0.0

    # final_rules: v5 moves a fine answer to the mean, leaves coarse answers and unanswered frames alone; without position_rule = v4 switch
    FR._SWITCH["test"] = MODEL
    ident = lambda x, y: (x, y)
    rec = dict(sig=SIG, alt=200.0, fine=dict(cands=[a, b], coarse_spots=[[0.0, 0.0]]))
    fine = dict(status="match", lat=0.0, lon=0.0, conf=0.5, why="fine")
    d, i = FR.apply(dict(switch_model="test", position_rule="ivw4"), fine, rec, ident, ident)
    assert d["status"] == "match" and d["why"] == "fine" and close((d["lat"], d["lon"]), (8.0, 0.0)) and i["position"]["rule"] == "ivw4", (d, i)
    assert "switch" not in i
    last = dict(fine, why="last_answer")
    assert FR.apply(dict(switch_model="test", position_rule="ivw4"), last, rec, ident, ident)[0] is last
    none = dict(status="no_match", lat=None, lon=None, conf=None, why="fallback_guess")
    assert FR.apply(dict(switch_model="test", position_rule="ivw4"), none, rec, ident, ident)[0]["status"] == "no_match"
    d4, i4 = FR.apply(dict(switch_model="test"), fine, rec, ident, ident)
    assert close((d4["lat"], d4["lon"]), (10.0, 0.0)) and "switch" in i4, "no position_rule: the v4 switch as before"
    assert FR.apply(dict(position_rule="ivw4"), fine, rec, ident, ident)[0] is fine, "position_rule needs switch_model"
    cfg = json.load(open(os.path.join(ROOT, "configs", "abstention_v5.json")))
    assert cfg["position_rule"] == "ivw4" and cfg["switch_model"] == "configs/switch_v4.json"
    print("check_position ok")


if __name__ == "__main__":
    main()
