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


def run(*, veto, rival_inliers=120, rival_lat=27.02):
    engine = ie.Engine.__new__(ie.Engine)
    engine.cfg = {name.lower(): value for name, value in vars(ie.D).items() if name.isupper()}
    arm = Path(__file__).resolve().parents[1] / "tools/param/arms/endterm_ours_no_abstention.json"
    engine.cfg.update(json.loads(arm.read_text())["fine_over"])
    engine.cfg.update(
        topk=2, accept_thr=145, fallback_ranks=(3, 2), fallback_accept_thr=188,
        verify_accept=None, ambiguity_rho=engine.cfg["ambiguity_rho"] if veto else 0.0,
        two_pass=False, gsd_retry=None,
        centre_fallback=False,
    )
    engine.last_candidate_s = 1.0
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
    engine.gate_ok = lambda *_a, **_k: True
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
         patch.object(ie.uav_position, "ground_point", side_effect=lambda _h, _q, tile, _s: (tile["lat"], 72.0)):
        answer = engine.infer(dict(height_agl_m=120, camera={"f_px": 200, "width": 320}), lambda: 7 - elapsed, emitted.append)
    assert attempted == queued == [0, 1]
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
    print("position veto and proposal withdrawal checks passed")
