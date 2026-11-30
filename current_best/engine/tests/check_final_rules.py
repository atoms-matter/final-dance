"""Self-check of nadirx/final_rules.py on hand-made records (numpy only; no pipeline, GPU or map).   python tests/check_final_rules.py"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
from nadirx import final_rules as FR  # noqa: E402

SIG = 9.0


def cand(rank, pos, inl, hs=1.0):
    return dict(rank=rank, stage="top5", look=None, inliers=inl, ok=True, pos=list(pos), spot=list(pos), h_scale=hs, h_rot=0.0, vz=None, move_m=5.0)


def rec(cands, ranker_spot, answer_z=None):
    r = dict(sig=SIG, alt=200.0, fine=dict(cands=cands, near=128.0, coarse_spots=[list(ranker_spot)], sig=SIG))
    for k in ("searched", "boq", "megaloc", "cfog_fine", "cfog_coarse", "struct"):
        r[k] = [list(ranker_spot)]
    if answer_z is not None:
        r["fine"]["answer_z"] = answer_z
    return r


ident = lambda la, lo: (la, lo)
fine = dict(status="match", lat=0.0, lon=0.0, conf=0.5, why="fine")
none = dict(status="no_match", lat=None, lon=None, conf=None, why="coarse_guess")


def main():
    good, other = (0.0, 0.0), (900.0, 0.0)
    # off: nothing changes (the decision object itself comes back)
    r = rec([cand(1, good, 40, hs=1.6)], good)
    assert FR.apply({}, fine, r, ident, ident)[0] is fine
    # pose veto: scale off by 60 % -> dropped; inside 25 % -> kept; a coarse answer is never vetoed
    cfg = dict(pose_veto=True, pose_scale_max=0.25)
    d, i = FR.apply(cfg, fine, r, ident, ident, (5.0, 5.0))
    assert d["status"] == "no_match" and i["veto"] == "pose" and d["why"] == "pose_veto"
    assert FR.apply(cfg, fine, rec([cand(1, good, 40, hs=1.1)], good), ident, ident)[0] is fine
    assert FR.apply(cfg, dict(fine, why="last_answer"), r, ident, ident)[0]["status"] == "match"
    # answer z veto: below the threshold dropped; missing z or no threshold kept
    cz = dict(answer_z_min=3.0)
    assert FR.apply(cz, fine, rec([cand(1, good, 40)], good, 1.5), ident, ident)[1]["veto"] == "answer_z"
    assert FR.apply(cz, fine, rec([cand(1, good, 40)], good, 4.0), ident, ident)[1]["veto"] is None
    assert FR.apply(cz, fine, rec([cand(1, good, 40)], good), ident, ident)[1]["veto"] is None
    # rescue: an unanswered frame whose best place has the rankers around it is answered; one the rankers disagree with is not
    t = dict(corroborate_t=0.98)
    d, i = FR.apply(t, none, rec([cand(1, good, 20)], good), ident, ident)
    assert d["status"] == "match" and d["why"] == "corroborate" and i["rescue"], (d, i)
    assert FR.apply(t, none, rec([cand(1, good, 20)], (5000.0, 0.0)), ident, ident)[0]["status"] == "no_match"
    assert FR.apply(t, none, rec([cand(1, good, 11)], good), ident, ident)[0]["status"] == "no_match", "under 12 inliers never counts"
    # a vetoed place is never rescued back, but another place with votes can be
    both = dict(cfg, **t)
    r2 = rec([cand(1, good, 40, hs=1.6)], good)
    d, i = FR.apply(both, fine, r2, ident, ident)
    assert d["status"] == "no_match" and i["veto"] == "pose" and i["rescue"] is None
    r3 = rec([cand(1, good, 40, hs=1.6), cand(2, other, 20)], other)
    d, i = FR.apply(both, fine, r3, ident, ident)
    assert d["status"] == "match" and abs(d["lat"] - other[0]) < 1e-6 and i["veto"] == "pose" and i["rescue"], (d, i)
    # fit_answer_z: a low-z wrong answer earns a cut; nothing to gain -> None
    from abstain.model import points  # noqa: F401
    rs = [dict(rec([cand(1, (0.0, 0.0), 40)], good, z), key=str(k), last_answer_z=6.0, flat_min_frac=0.0, info_frac=1.0) for k, z in enumerate([5, 6, 7, 8])]
    for r_ in rs:
        r_["fine"]["cands"][0]["pos"] = [0.0, 0.0]
    bad = dict(rs[0], key="bad")
    bad["fine"] = dict(rs[0]["fine"], cands=[cand(1, (900.0, 0.0), 40)], answer_z=1.0)
    t_, g = FR.fit_answer_z(rs[1:] + [bad])
    assert t_ == 6.0 and g == 20, (t_, g)                                  # drops only the wrong answer (z 1.0), keeps the good ones (z 6, 7, 8)
    assert FR.fit_answer_z(rs[1:])[0] is None                                # no wrong answer to catch: no cut pays
    print("check_final_rules ok")


if __name__ == "__main__":
    main()
