"""Self-check of corro_safe in nadirx/final_rules.py on hand-made records (numpy only).   python tests/check_corro_safe.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
from nadirx import final_rules as FR  # noqa: E402

SIG = 9.0
ident = lambda la, lo: (la, lo)
none = dict(status="no_match", lat=None, lon=None, conf=None, why="coarse_guess")


def cand(rank, pos, inl, hs=1.0, hr=0.0, vz=None):
    return dict(rank=rank, stage="top5", look=None, inliers=inl, ok=True, pos=list(pos), spot=list(pos), h_scale=hs, h_rot=hr, vz=vz, move_m=5.0)


def rec(cands, ranker_spot, z=5.0, z_rep=5.0):
    r = dict(sig=SIG, alt=200.0, z_sweep=z, z_reported=z_rep, fine=dict(cands=cands, near=128.0, coarse_spots=[list(ranker_spot)], sig=SIG))
    for k in ("reported", "boq", "megaloc", "cfog_fine", "cfog_coarse", "struct"):
        r[k] = [list(ranker_spot)]
    return r


def main():
    good, far = (0.0, 0.0), (1000.0, 0.0)
    team = dict(corroborate_t=0.98)
    safe = dict(team, corro_safe=True)

    right = rec([cand(1, good, 20)], good)                                        # in reach, no rival, pose identity
    masked = rec([cand(1, good, 20)], good, z=3.0, z_rep=3.5)                     # rankers agree, but no strong token peak
    rival = rec([cand(1, good, 15, hs=1.5), cand(2, far, 14)], good)              # near-equal rival 1 km away, bad pose, no verify z
    verified = rec([cand(1, good, 15, hs=1.5, vz=6.5), cand(2, far, 14, vz=2.0)], good)

    # off: corro_safe False gives the team's rule exactly
    for r in (right, masked, rival, verified):
        assert FR.apply(team, none, r, ident, ident)[0]["why"] == "corroborate", "team rule rescues all four"
        assert FR.apply(dict(team, corro_safe=False), none, r, ident, ident)[0]["status"] == "match"
    # on
    d, i = FR.apply(safe, none, right, ident, ident)
    assert d["status"] == "match" and d["why"] == "corro_safe" and i["safe"]["reach"] and i["safe"]["margin"] and i["safe"]["pose"], (d, i)
    d, i = FR.apply(safe, none, masked, ident, ident)
    assert d["status"] == "no_match" and i["safe"]["reach"] is False and i["rescue"] is None, (d, i)
    d, i = FR.apply(safe, none, rival, ident, ident)
    assert d["status"] == "no_match" and not (i["safe"]["verify"] or i["safe"]["margin"] or i["safe"]["pose"]), (d, i)
    d, i = FR.apply(safe, none, verified, ident, ident)
    assert d["status"] == "match" and i["safe"]["verify"] and not i["safe"]["margin"], (d, i)
    # two checks needed: the verified-only place is refused, the right one (margin + pose) still answered
    assert FR.apply(dict(safe, corro_need=2), none, verified, ident, ident)[0]["status"] == "no_match"
    assert FR.apply(dict(safe, corro_need=2), none, right, ident, ident)[0]["status"] == "match"
    # reach only (need 0): the rival frame is answered, the masked one is not
    assert FR.apply(dict(safe, corro_need=0), none, rival, ident, ident)[0]["status"] == "match"
    assert FR.apply(dict(safe, corro_need=0), none, masked, ident, ident)[0]["status"] == "no_match"
    # strong vote: six rankers on the place (score ~6) skips the extra checks, never the reach check
    assert FR.apply(dict(safe, corro_strong_t=3.0), none, rival, ident, ident)[0]["status"] == "match"
    assert FR.apply(dict(safe, corro_strong_t=3.0), none, masked, ident, ident)[0]["status"] == "no_match"
    # reach threshold is a setting
    assert FR.apply(dict(safe, corro_reach_z=3.0), none, masked, ident, ident)[0]["status"] == "match"
    # a vote below corroborate_t never reaches the checks
    low = rec([cand(1, good, 20)], (5000.0, 0.0))
    d, i = FR.apply(safe, none, low, ident, ident)
    assert d["status"] == "no_match" and "safe" not in i
    # a fine answer is never touched by corro_safe
    fine = dict(status="match", lat=0.0, lon=0.0, conf=0.5, why="fine")
    assert FR.apply(safe, fine, masked, ident, ident)[0] is fine
    # reach off: the masked frame passes on its own checks (margin + pose)
    assert FR.apply(dict(safe, corro_reach_z="off"), none, masked, ident, ident)[0]["status"] == "match"
    # vz_min: a place without verify z fails; one with 6.5 passes
    vz2 = dict(safe, corro_reach_z="off", corro_need=0, corro_vz_min=1.5)
    assert FR.apply(vz2, none, right, ident, ident)[0]["status"] == "no_match"
    assert FR.apply(vz2, none, verified, ident, ident)[0]["status"] == "match"
    # high altitude: below the limit nothing changes; above it the place needs verify z >= corro_high_vz
    ha = dict(safe, corro_reach_z="off", corro_need=0, corro_high_alt_m=1500.0, corro_high_vz=2.0)
    assert FR.apply(ha, none, right, ident, ident)[0]["status"] == "match"                       # alt 200 m
    high = dict(right, alt=1800.0)
    assert FR.apply(ha, none, high, ident, ident)[0]["status"] == "no_match"
    assert FR.apply(ha, none, dict(verified, alt=1800.0), ident, ident)[0]["status"] == "match"   # vz 6.5
    print("check_corro_safe ok")


if __name__ == "__main__":
    main()
