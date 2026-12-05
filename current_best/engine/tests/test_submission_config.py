"""The submission configs must stay identical to the board arms they were measured as (only the comment differs)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nadirx.config import Z_RESCUE_KEYS, z_rescue_keys

ENGINE = Path(__file__).resolve().parents[1]
PAIRS = ("the_chosen_one", "the_chosen_one_w", "the_chosen_one_final")      # configs/<name>.json = tools/param/arms/<name>.json


def test_submission_config_matches_board_arm():
    for name in PAIRS:
        cfg = json.loads((ENGINE / "configs" / f"{name}.json").read_text())
        arm = json.loads((ENGINE / "tools" / "param" / "arms" / f"{name}.json").read_text())
        cfg.pop("_comment"); arm.pop("_comment")
        assert cfg == arm, name


def test_entry_points_default_to_the_submission_config():
    for name in ("run", "preprocess"):
        assert "configs/the_chosen_one_final.json" in (ENGINE / name).read_text()


def test_board_arms_keep_their_measured_verify_order():
    """main defaults to verify-then-veto (PR 11, 4 Dec); the board numbers of these arms used the older order. The 86-version search is off
    in them as on main (it only filled the unscored no_match guess)."""
    for name in PAIRS:
        for p in (ENGINE / "configs" / f"{name}.json", ENGINE / "tools" / "param" / "arms" / f"{name}.json"):
            d = json.loads(p.read_text())
            assert d["fine_over"]["veto_before_verify"] is True and d["fallback"] is False, p


def test_final_arm_carries_the_users_settings():
    """5 Dec user's settings: BoQ / MegaLoc on, rank-1 fusion below z 4, hybrid diagonal looks (IDEA-536), NADIR_FIT_DIRECT, 26 s."""
    d = json.loads((ENGINE / "configs" / "the_chosen_one_final.json").read_text())
    assert d["no_desc"] is False and d["rank1_fusion_below_z"] == 4.0 and d["looks"] == "tail" and d["looks_top_z"] == 6.1
    assert d["fine_over"]["topk"] == 9 and d["fine_over"]["fallback_ranks"] == [10, 30]
    assert d["looks_dirs"] == [[1, 1], [-1, -1], [-1, 1], [1, -1]] and d["env"]["NADIR_FIT_DIRECT"] == "1" and d["answer_s"] == 26.0
    assert d["early_fine"] == 2 and d["v2_verify"] == "fused" and d["env"]["NADIR_RANSAC_RECOUNT"] == "1"


def test_centre_fallback_off():
    """5 Dec: the centre fallback stage is off in every submission config (no effect on own sets; d1 / dev2 unchanged)."""
    for name in PAIRS:
        for d in (ENGINE / "configs" / f"{name}.json", ENGINE / "tools" / "param" / "arms" / f"{name}.json"):
            assert z_rescue_keys(json.loads(d.read_text())["fine_over"])["centre_fallback"] is False, d


def test_single_verify_pass():
    """5 Dec: only the mid-chain verify-accept runs (verify_mid on, verify_end false) in every submission config."""
    for name in PAIRS:
        for d in (ENGINE / "configs" / f"{name}.json", ENGINE / "tools" / "param" / "arms" / f"{name}.json"):
            fo = z_rescue_keys(json.loads(d.read_text())["fine_over"])
            assert fo["verify_end"] is False and fo["verify_mid"], d   # verify_accept itself comes from fine_bs/container/config/mvp.json ([20, 5, 1])


def test_final_config_vetoes_verify_answers():
    """5 Dec (user): the position veto also checks verify answers in the submission config."""
    for p in (ENGINE / "configs" / "the_chosen_one_final.json", ENGINE / "tools" / "param" / "arms" / "the_chosen_one_final.json"):
        assert z_rescue_keys(json.loads(p.read_text())["fine_over"])["veto_verify"] is True, p


def test_gsd_retry_off():
    """5 Dec (user): the 1.5x gsd retry is off in the submission config (fine_over gsd_retry null overrides mvp.json's [1.5])."""
    for p in (ENGINE / "configs" / "the_chosen_one_final.json", ENGINE / "tools" / "param" / "arms" / "the_chosen_one_final.json"):
        fo = z_rescue_keys(json.loads(p.read_text())["fine_over"])
        assert "gsd_retry" in fo and fo["gsd_retry"] is None, p


def test_z_rescue_no_margin_no_time_floor():
    """5 Dec (user): z rescue has no far-rival margin and no 3 s minimum; the frame clock still stops scoring."""
    for p in (ENGINE / "configs" / "the_chosen_one_final.json", ENGINE / "tools" / "param" / "arms" / "the_chosen_one_final.json"):
        fo = z_rescue_keys(json.loads(p.read_text())["fine_over"])
        assert fo["verify_accept"] == [20, 5, None] and fo["verify_mid_min_s"] == 0.0 and fo["verify_clock_stop"] is True, p


def test_pooled_tilt_weight():
    """5 Dec (user): one pooled tilt-weight calibration, no altitude bands."""
    for p in (ENGINE / "configs" / "the_chosen_one_final.json", ENGINE / "tools" / "param" / "arms" / "the_chosen_one_final.json"):
        w = z_rescue_keys(json.loads(p.read_text())["fine_over"])["image_tilt_weight_frame"]
        assert w == {"bands": [], "s_imu": [1.0], "cal": [17.49079468258229]}, p


def test_final_config_uses_z_rescue_names():
    """5 Dec (user): the submission config names the check "z rescue"; every name translates to the engine's key."""
    for p in (ENGINE / "configs" / "the_chosen_one_final.json", ENGINE / "tools" / "param" / "arms" / "the_chosen_one_final.json"):
        fo = json.loads(p.read_text())["fine_over"]
        assert not [k for k in fo if k in Z_RESCUE_KEYS.values()], p
        assert {k for k in fo if k in Z_RESCUE_KEYS} >= {"z_rescue_accept", "z_rescue_mid", "z_rescue_end", "veto_z_rescue"}, p
        assert z_rescue_keys(fo)["verify_accept"] == [20, 5, None], p
    try:
        z_rescue_keys(dict(z_rescue_mid=1.0, verify_mid=3.5))
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting names must fail")


def test_late_z_rescue_on():
    """5 Dec (user): a second z rescue after ranks 6-30, lower bars (12 inliers, z 4.5), no margin; the position veto still applies."""
    for p in (ENGINE / "configs" / "the_chosen_one_final.json", ENGINE / "tools" / "param" / "arms" / "the_chosen_one_final.json"):
        fo = z_rescue_keys(json.loads(p.read_text())["fine_over"])
        assert fo["verify_late"] == [12, 4.5] and fo["veto_verify"] is True, p
