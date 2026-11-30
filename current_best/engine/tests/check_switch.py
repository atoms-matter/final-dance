"""Self-check of abstain/switch.py and its switch in nadirx/final_rules.py on hand-made records (pure python).   python tests/check_switch.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from abstain import switch as SW  # noqa: E402
from nadirx import final_rules as FR  # noqa: E402

SIG = 10.0
# one stump on feature 0 (jack / sigma): stable members predicted at 0.5 sigma, unstable at 2.5
MODEL = dict(base=0.0, trees=[[[0, 1.0, 1, 2, 0.0, False], [0, 0.0, 0, 0, 0.5, True], [0, 0.0, 0, 0, 2.5, True]]], margin=0.3, radius=4.0)


def cand(pos, inl, jack, ok=True):
    return dict(rank=1, stage="top5", look=None, inliers=inl, ok=ok, pos=list(pos), spot=list(pos), jack_m=jack, move_m=0.0, h_rot=0.0, h_scale=1.0,
                hull=0.2, vz=None)


def main():
    a, b = cand((0.0, 0.0), 60, 30.0), cand((15.0, 0.0), 20, 2.0)        # the answer is unstable, a weaker member 1.5 sigma away is stable
    assert SW.predict(MODEL, SW.feats(a, SIG)) == 2.5 and SW.predict(MODEL, SW.feats(b, SIG)) == 0.5
    c, gain = SW.pick(MODEL, [a, b], (0.0, 0.0), SIG)
    assert c is b and abs(gain - 2.0) < 1e-9
    assert SW.pick(MODEL, [a, cand((15.0, 0.0), 20, 28.0)], (0.0, 0.0), SIG)[0] is None, "no predicted gain: keep"
    assert SW.pick(MODEL, [a, cand((45.0, 0.0), 20, 2.0)], (0.0, 0.0), SIG)[0] is None, "beyond 4 sigma is not a member"
    assert SW.pick(MODEL, [a, cand((15.0, 0.0), 11, 2.0)], (0.0, 0.0), SIG)[0] is None, "under 12 inliers never counts"
    assert SW.pick(MODEL, [a, cand((15.0, 0.0), 20, 2.0, ok=False)], (0.0, 0.0), SIG)[0] is None, "geometry gate failed"
    assert SW.pick(MODEL, [b], (500.0, 0.0), SIG)[0] is None, "the answer is not a logged candidate (coarse answer): keep"
    # the shipped model loads and predicts a finite error
    m = SW.load(os.path.join(ROOT, "configs", "switch_v4.json"))
    assert 0.0 < SW.predict(m, SW.feats(a, SIG)) < 8.0 and list(m["feats"]) == list(SW.FEATS)
    assert SW.predict(m, SW.feats(a, SIG)) >= SW.predict(m, SW.feats(b, SIG)), "monotone: less stable cannot be predicted better"

    # final_rules: off = the decision object itself; on = a fine answer moves, a coarse answer and an unanswered frame do not
    FR._SWITCH["test"] = MODEL
    ident = lambda x, y: (x, y)
    rec = dict(sig=SIG, alt=200.0, fine=dict(cands=[a, b], coarse_spots=[[0.0, 0.0]]))
    fine = dict(status="match", lat=0.0, lon=0.0, conf=0.5, why="fine")
    assert FR.apply({}, fine, rec, ident, ident)[0] is fine
    d, i = FR.apply(dict(switch_model="test"), fine, rec, ident, ident)
    assert d["status"] == "match" and d["why"] == "fine" and (d["lat"], d["lon"]) == (15.0, 0.0) and i["switch"]["inliers"] == 20, (d, i)
    last = dict(fine, why="last_answer")
    assert FR.apply(dict(switch_model="test"), last, rec, ident, ident)[0] is last
    none = dict(status="no_match", lat=None, lon=None, conf=None, why="fallback_guess")
    assert FR.apply(dict(switch_model="test"), none, rec, ident, ident)[0]["status"] == "no_match"
    # v4 rescue family "geom": n and inl are one vote
    ok, chk = FR.safe_checks(dict(corro_checks=["geom"], corro_need=1, corro_reach_z="off"), dict(rec, fine=dict(cands=[a], coarse_spots=[[0.0, 0.0]])),
                             __import__("abstain.place", fromlist=["places"]).places(dict(rec, fine=dict(cands=[a], coarse_spots=[[0.0, 0.0]])))[0], [], 2.0)
    assert chk["geom"] == (chk["n"] or chk["inl"]) and chk["inl"]
    # v5 second rescue (the v1.1 rule): a place the rankers back from 2 families with no look-alike is answered; a look-alike blocks it
    spot = [0.0, 0.0]
    r2 = dict(sig=SIG, alt=200.0, fine=dict(cands=[cand((0.0, 0.0), 30, 2.0)], coarse_spots=[spot]),
              **{k: [spot] for k in ("reported", "boq", "megaloc", "cfog_fine", "cfog_coarse", "struct")})
    v11 = dict(t=1.652, rule=dict(families=2, lookalike=0.7))
    assert FR.rescue_v11(v11, r2) is not None
    r3 = dict(r2, fine=dict(cands=[cand((0.0, 0.0), 30, 2.0), cand((900.0, 0.0), 25, 2.0)], coarse_spots=[spot]))
    assert FR.rescue_v11(v11, r3) is None, "a far place with >= 0.7x the inliers is a look-alike"
    d, i = FR.apply(dict(final_rules=True, second_rescue=v11), none, r2, ident, ident)
    assert d["status"] == "match" and i.get("second_rescue"), (d, i)
    # v5 swap: a fine answer no ranker supports is replaced by a place the v1.1 rule accepts; a supported answer is kept
    far = [5000.0, 0.0]
    r4 = dict(sig=SIG, alt=2000.0, fine=dict(cands=[cand((0.0, 0.0), 14, 2.0), cand(tuple(far), 27, 2.0)], coarse_spots=[spot]),
              **{k: [spot] for k in ("reported", "boq", "megaloc", "cfog_fine", "cfog_coarse", "struct")})
    sw = dict(final_rules=True, second_rescue=v11, swap_vote_max=0.5)
    ans_far = dict(fine, lat=far[0], lon=far[1])
    d, i = FR.apply(sw, ans_far, r4, ident, ident)
    assert (d["lat"], d["lon"]) == (0.0, 0.0) and i.get("swap"), (d, i)
    ans_near = dict(fine, lat=0.0, lon=0.0)
    assert FR.apply(sw, ans_near, r4, ident, ident)[0] is ans_near, "a supported answer is never swapped"
    assert FR.apply(dict(sw, swap_vote_max=None), ans_far, r4, ident, ident)[0] is ans_far, "swap off: unchanged"
    print("check_switch ok")


if __name__ == "__main__":
    main()
