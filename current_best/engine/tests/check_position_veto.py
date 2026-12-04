"""Check the position veto and withdrawal of an earlier fine match."""
import json
import os
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fine_bs"))
from nadir import ir_engine as ie


def run(*, veto, rival_inliers=120, rival_lat=27.02, verify_z=None, accept=145, cut=False, verify_s_min=None, gate_fail=(), two_pass_inl=None, **extra):
    engine = ie.Engine.__new__(ie.Engine)
    engine.cfg = {name.lower(): value for name, value in vars(ie.D).items() if name.isupper()}
    arm = Path(__file__).resolve().parents[1] / "tools/param/arms/endterm_ours_no_abstention.json"
    engine.cfg.update(json.loads(arm.read_text())["fine_over"])
    engine.cfg.update(
        topk=2, accept_thr=accept, fallback_ranks=(3, 2), fallback_accept_thr=188,
        verify_accept=None if verify_z is None else [20, 5, 1], verify_threads=1, ambiguity_rho=engine.cfg["ambiguity_rho"] if veto else 0.0,
        two_pass=bool(extra.pop("two_pass", False)) or two_pass_inl is not None, gsd_retry=None,
        centre_fallback=False,
    )
    engine.cfg.update(extra)
    if verify_s_min is not None:
        engine.cfg["verify_s_min"] = verify_s_min
    engine.last_candidate_s = 1.0
    engine.last_crop_wait_s = engine.last_crop_read_s = 0.0     # crop-aware budget state (speed-port 652d8a2), set in Engine.__init__
    engine.dem = engine.coarse = None
    engine._g = 1.0
    engine._rq = None
    engine.me = SimpleNamespace()
    engine.match = None
    engine.tid = ["first", "rival", "late"]
    engine.T = SimpleNamespace(
        lat_min=SimpleNamespace(values=[27.0, 27.02, 27.04]),
        lat_max=SimpleNamespace(values=[27.01, 27.03, 27.05]),
        lon_min=SimpleNamespace(values=[72.0] * 3),
        lon_max=SimpleNamespace(values=[72.01] * 3),
    )
    engine.retrieve = lambda *_: (np.arange(3), None)
    engine._tile_alt = lambda *_: None
    engine._match_feats = lambda *_: {}
    engine.gate_ok = lambda _h, _w, _hh, inliers=None, **_k: inliers not in gate_fail
    engine.query_images = lambda _: (np.ones((64, 64), dtype=np.uint8),) * 2
    attempted, queued, emitted = [], [], []
    elapsed = 0.0

    def submit(_crop, tile, *_):
        queued.append(tile)
        ready = Future()
        ready.set_result((np.full((64, 64), tile + 1, dtype=np.uint8), {"lat": [27.0, rival_lat, 27.04][tile]}))
        return ready

    def match(_model, _kind, _query, crop, *_a, **_k):
        nonlocal elapsed
        tile = int(crop[0, 0]) - 1
        attempted.append(tile)
        elapsed += 1.0
        if two_pass_inl is not None and len(attempted) == 3:     # the two-pass re-match of the near miss
            return dict(H=np.eye(3), inliers=two_pass_inl), 1
        return dict(H=np.eye(3), inliers=(240, rival_inliers, 200)[tile]), 1

    def result(best, _rec, _shape, dbg, final=False):
        return dict(status="matched", confidence=best["inl"], stage=best["stage"], debug=dbg)

    engine._crop_geometry = lambda tile, *_: (tile,)
    engine.pool = SimpleNamespace(submit=submit)
    engine.mm = SimpleNamespace(match_candidate=match)
    engine.result = result
    with patch.dict(os.environ, NADIR_ADAPTER_MAX_ALT="", NADIR_LOWALT_THR=""), \
         patch.object(ie, "time", SimpleNamespace(perf_counter=lambda: elapsed)), \
         patch.object(ie, "homography_ok", return_value=True), \
         patch.object(ie, "verify_z", side_effect=lambda _q, crop, _h: (verify_z or {}).get(int(crop[0, 0]) - 1, float("nan"))), \
         patch.object(ie.uav_position, "ground_point", side_effect=lambda _h, _q, tile, _s: (tile["lat"], 72.0)):
        answer = engine.infer(dict(height_agl_m=120, camera={"f_px": 200, "width": 320}), lambda: 0.0 if cut and len(attempted) == 2 else 7 - elapsed, emitted.append)
    assert queued == [0, 1] and attempted[:2] == [0, 1]
    if verify_z is not None or two_pass_inl is not None:
        answer["_emitted"] = [p["confidence"] for p in emitted]
        return answer
    assert [p["confidence"] for p in emitted] == [240]
    return answer


if __name__ == "__main__":
    answer = run(veto=True)
    assert answer["status"] == "no_match" and answer["revoke"]
    assert answer["debug"]["ambiguous_far"] == 120
    assert answer["debug"]["revoked"] == 240

    assert run(veto=False)["status"] == "matched"
    assert run(veto=True, rival_inliers=119)["status"] == "matched"
    assert run(veto=True, rival_lat=27.0001)["status"] == "matched"

    # 4 Dec order: verify-accept first, then the veto on whatever answer exists
    z = {0: 8.0, 1: 2.0}     # tile 0 verifies, its rival tile 1 does not
    a = run(veto=True, accept=1000, verify_z=z)     # no fine answer; verify picks tile 0; rival with 120 >= 0.5 x 240 inliers far away
    assert a["status"] == "no_match" and a["debug"]["verify"]["accepted"] and a["debug"]["ambiguous_far"] == 120
    a = run(veto=True, accept=1000, verify_z=z, rival_inliers=119)     # rival too weak: the verify answer stands
    assert a["status"] == "matched" and a["stage"] == "verify"
    a = run(veto=True, verify_z=z)      # fine answer vetoed: verify no longer runs to replace it
    assert a["status"] == "no_match" and "verify" not in a["debug"]
    a = run(veto=True, accept=1000, verify_z=z, cut=True)      # the clock runs out right after matching: the verify_s_min gate (3 s) skips verify
    assert a["status"] == "no_match" and "verify" not in a["debug"]
    a = run(veto=True, accept=1000, verify_z=z, cut=True, verify_s_min=-1.0)      # gate off: each z call sees the clock out, nothing scored, nothing accepted
    assert a["status"] == "no_match" and a["debug"]["verify"]["cut"] == 2 and not a["debug"]["verify"]["accepted"]

    # 5 Dec abstention review, in the shipped order (veto_before_verify): verify answers bypassed the veto and the geometry gate
    a = run(veto=True, accept=1000, verify_z=z, veto_before_verify=True)     # the hole: a verify answer with a far 120-inlier rival is kept
    assert a["status"] == "matched" and a["stage"] == "verify"
    a = run(veto=True, accept=1000, verify_z=z, veto_before_verify=True, veto_verify=True)     # veto_verify: refused, and withdrawn
    assert a["status"] == "no_match" and a["debug"]["verify"]["vetoed_far"] == 120 and not a["debug"]["verify"]["accepted"]
    a = run(veto=True, accept=1000, verify_z=z, veto_before_verify=True, veto_verify=True, gate_fail=(120,))     # the rival failed the gate: not counted
    assert a["status"] == "matched" and a["stage"] == "verify"
    a = run(veto=False, accept=1000, verify_z=z, gate_fail=(240,))     # the hole: tile 0 failed the geometry gate yet verify answers with it
    assert a["status"] == "matched" and a["debug"]["verify"]["gate"] == [False, True]
    a = run(veto=False, accept=1000, verify_z=z, gate_fail=(240,), verify_gate_only=True)     # verify_gate_only: refused
    assert a["status"] == "no_match" and not a["debug"]["verify"]["accepted"]
    a = run(veto=False, accept=1000, verify_z={0: 8.0, 1: 8.0}, gate_fail=(240,), verify_gate_only=True)     # tile 1 passes the gate, but gate-failed tile 0 is an equally peaked far rival
    assert a["status"] == "no_match"
    # verify_far_pos: tiles 0 and 1 matched the same spot (ground points 11 m apart) though their tile centres are 2.2 km apart
    same = dict(veto=False, accept=1000, verify_z={0: 8.0, 1: 8.0}, rival_lat=27.0001)
    assert run(**same)["status"] == "no_match"                         # tile centres: counted as an equally peaked far rival
    a = run(**same, verify_far_pos=True)                                 # matched positions: not a rival
    assert a["status"] == "matched" and a["stage"] == "verify"
    a = run(veto=False, accept=1000, verify_z={0: 8.0, 1: 8.0}, verify_far_pos=True)     # matched 2.2 km apart: still a rival
    assert a["status"] == "no_match"
    # verify_two_pass: the tightened near miss joins the verify candidates
    a = run(veto=False, accept=1000, verify_z=z, two_pass=True)
    assert "two_pass" not in [c[1] for c in a["debug"]["verify"]["cands"]]
    a = run(veto=False, accept=1000, verify_z=z, two_pass=True, verify_two_pass=True)
    assert "two_pass" in [c[1] for c in a["debug"]["verify"]["cands"]]
    # 5 Dec: the two-pass proposal is checked for ambiguity before it is sent, like every other fine proposal
    a = run(veto=True, accept=250, two_pass_inl=260)                         # near miss tile 0 (240) -> 260; rival 120 < 130: sent and kept
    assert a["status"] == "matched" and a["stage"] == "two_pass" and a["_emitted"] == [260]
    a = run(veto=True, accept=250, two_pass_inl=260, rival_inliers=140)      # rival 140 >= 130: not sent, then refused by the final veto
    assert a["status"] == "no_match" and a["_emitted"] == []
    print("position veto and proposal withdrawal checks passed")
    # 5 Dec rescue switches: margin removed (m None), a second lower-bar pass after the late stages (verify_late), and the clock stop
    tie = {0: 8.0, 1: 8.0}
    assert run(veto=False, accept=1000, verify_z=tie)["status"] == "no_match"
    a = run(veto=False, accept=1000, verify_z=tie, verify_accept=[20, 5, None])
    assert a["status"] == "matched" and a["stage"] == "verify"
    low = {0: 4.7, 1: 4.6}
    assert run(veto=False, accept=1000, verify_z=low)["status"] == "no_match"
    a = run(veto=False, accept=1000, verify_z=low, verify_late=[12, 4.5])
    assert a["status"] == "matched" and a["stage"] == "verify" and a["debug"]["verify_late"]["accepted"]
    a = run(veto=False, accept=1000, verify_z=low, verify_late=[12, 4.5, 1])     # margin kept in the late pass: the far rival refuses it
    assert a["status"] == "no_match" and not a["debug"]["verify_late"]["accepted"]
    a = run(veto=True, accept=1000, verify_z=low, verify_late=[12, 4.5], veto_before_verify=True, veto_verify=True)     # the position veto still applies
    assert a["status"] == "no_match" and a["debug"]["verify_late"]["vetoed_far"] == 120
    a = run(veto=False, accept=1000, verify_z=low, verify_late=[12, 4.5], cut=True, verify_s_min=-1.0, verify_accept=[20, 5, None])     # clock out: nothing scored, nothing accepted
    assert a["status"] == "no_match" and "verify_late" not in a["debug"]
    print("check_position_veto ok")
