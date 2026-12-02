"""3 Dec self-check: the family rescue rule (cfg corro_family_rule, nadirx/final_rules.rescue_family). CPU only, no models.

  python tests/check_family_rule.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nadirx import final_rules as FR  # noqa: E402

SIG = 10.0          # vote radius = max(128 m, 8 sigma) = 128 m


def cand(x, inl, rank=1):
    return dict(ok=True, pos=[float(x), 0.0], inliers=inl, rank=rank, stage="top5", vz=3.0, h_scale=1.0, h_rot=0.0, move_m=5.0, hull=0.3)


def frec(cands, **lists):
    r = dict(sig=SIG, alt=300.0, fine=dict(cands=cands, coarse_spots=[]))
    r.update({k: [list(v)] for k, v in lists.items()})
    return r


cfg = dict(FR.DEFAULTS, final_rules=True, corro_safe=True, corro_reach_z="off", corro_require=["margin"], corro_checks=["margin", "geom"],
           corro_need=1, corro_inl_min=20, corro_family_rule=dict(require=["token", "edge"], unique=True))
no_answer = dict(status="no_match", why="fallback_guess")
xy = lambda la, lo: (float(lo), float(la))
ll = lambda x, y: (float(y), float(x))

# 1. place at x=0 backed by the sweep (token family) and cfog_fine (edge family): rescued
r = frec([cand(0, 60), cand(2000, 20, rank=2)], searched=(30, 0), cfog_fine=(-40, 0))
out, info = FR.apply(cfg, no_answer, r, xy, ll)
assert out["status"] == "match" and abs(out["lon"]) < 1e-6, (out, info)
assert sorted(info["safe"]["families"]) == ["edge", "token"], info

# 2. only the token family backs it: declined when both are required, rescued when only token is required
r = frec([cand(0, 60), cand(2000, 20, rank=2)], reported=(10, 0), cfog_fine=(900, 0))
assert FR.apply(cfg, no_answer, r, xy, ll)[0]["status"] == "no_match"
tok = dict(cfg, corro_family_rule=dict(require=["token"], unique=True))
assert FR.apply(tok, no_answer, frec([cand(0, 60), cand(2000, 20, rank=2)], reported=(10, 0), cfog_fine=(900, 0)), xy, ll)[0]["status"] == "match"

# 3. uniqueness: two places, each backed by both families (one family's two rankers point at different places) -> ambiguous, declined
r = frec([cand(0, 60), cand(1000, 55, rank=2)], reported=(0, 0), searched=(1000, 0), cfog_fine=(0, 0), struct=(1000, 0))
out, info = FR.apply(cfg, no_answer, r, xy, ll)
assert out["status"] == "no_match" and info["safe"].get("family_ambiguous"), info
# ... and without uniqueness the stronger one is rescued, if it passes the margin check (60 < 2 x 55: it does not)
nou = dict(cfg, corro_family_rule=dict(require=["token", "edge"], unique=False))
assert FR.apply(nou, no_answer, frec([cand(0, 60), cand(1000, 55, rank=2)], reported=(0, 0), searched=(1000, 0), cfog_fine=(0, 0),
                                    struct=(1000, 0)), xy, ll)[0]["status"] == "no_match"

# 4. backed by both families but fails the margin check (a rival 2 km away with more than half the inliers): declined
r = frec([cand(0, 60), cand(2000, 40, rank=2)], searched=(0, 0), cfog_coarse=(0, 0))
assert FR.apply(cfg, no_answer, r, xy, ll)[0]["status"] == "no_match"

# 5. the altitude cap still applies: at or above corro_high_alt_m nothing is rescued
cap = dict(cfg, corro_high_alt_m=250, corro_high_vz=1e9)
assert FR.apply(cap, no_answer, frec([cand(0, 60), cand(2000, 20, rank=2)], searched=(30, 0), cfog_fine=(-40, 0)), xy, ll)[0]["status"] == "no_match"

# 6. off by default: without corro_family_rule the old vote decides (corroborate_t unset -> no rescue)
old = {k: v for k, v in cfg.items() if k != "corro_family_rule"}
assert FR.apply(old, no_answer, frec([cand(0, 60)], searched=(0, 0), cfog_fine=(0, 0)), xy, ll)[0]["status"] == "no_match"
print("check_family_rule ok")
