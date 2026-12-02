"""3 Dec self-check: the rescue's altitude cap measured above the DEM ground under the place (cfg corro_high_alt_ref "agl",
nadirx/final_rules.safe_checks reading frec["_agl_at"]). CPU only.

  python tests/check_rescue_agl_cap.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nadirx import final_rules as FR  # noqa: E402

place = dict(pos=[100.0, 200.0], x=[3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], inliers=40, n=3)
cfg = dict(FR.DEFAULTS, final_rules=True, corro_safe=True, corro_reach_z="off", corro_require=["margin"],
           corro_checks=["margin", "ratio", "vz", "geom"], corro_need=2, corro_high_alt_m=1500, corro_high_vz=1e9)


def alt_ok(cfg_, alt, agl):
    frec = dict(sig=10.0, alt=alt, fine=dict(cands=[]), _agl_at=(lambda x, y: agl) if agl is not None else None)
    if agl is None:
        frec.pop("_agl_at")
    _, chk = FR.safe_checks(cfg_, frec, place, [place], 2.0)
    return chk["alt_ok"], chk["h_cap"]


agl = dict(cfg, corro_high_alt_ref="agl")
assert alt_ok(cfg, 1400.0, 1700.0) == (True, 1400.0), "default: the cap reads the metadata altitude, not the DEM"
assert alt_ok(agl, 1400.0, 1700.0) == (False, 1700.0), "agl: 1,400 m above take-off over a valley is 1,700 m above ground -> capped"
assert alt_ok(agl, 1600.0, 1300.0) == (True, 1300.0), "agl: 1,600 m above take-off over a ridge is 1,300 m above ground -> allowed"
assert alt_ok(agl, 1600.0, None) == (False, 1600.0), "agl without a DEM falls back to the metadata altitude"
print("check_rescue_agl_cap ok")
