"""The submission configs must stay identical to the board arms they were measured as (only the comment differs)."""
import json
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
PAIRS = ("the_chosen_one", "the_chosen_one_w")      # configs/<name>.json = tools/param/arms/<name>.json


def test_submission_config_matches_board_arm():
    for name in PAIRS:
        cfg = json.loads((ENGINE / "configs" / f"{name}.json").read_text())
        arm = json.loads((ENGINE / "tools" / "param" / "arms" / f"{name}.json").read_text())
        cfg.pop("_comment"); arm.pop("_comment")
        assert cfg == arm, name


def test_entry_points_default_to_the_submission_config():
    for name in ("run", "preprocess"):
        assert "configs/the_chosen_one_w.json" in (ENGINE / name).read_text()


def test_board_arms_keep_their_measured_verify_order():
    """main defaults to verify-then-veto (PR 11, 4 Dec); the board numbers of these arms used the older order. The 86-version search is off
    in them as on main (it only filled the unscored no_match guess)."""
    for name in PAIRS:
        for p in (ENGINE / "configs" / f"{name}.json", ENGINE / "tools" / "param" / "arms" / f"{name}.json"):
            d = json.loads(p.read_text())
            assert d["fine_over"]["veto_before_verify"] is True and d["fallback"] is False, p
