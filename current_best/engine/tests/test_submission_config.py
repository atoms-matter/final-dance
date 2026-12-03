"""The submission config must stay identical to the board arm it was measured as (only the comment differs)."""
import json
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]


def test_submission_config_matches_board_arm():
    cfg = json.loads((ENGINE / "configs" / "the_chosen_one.json").read_text())
    arm = json.loads((ENGINE / "tools" / "param" / "arms" / "the_chosen_one.json").read_text())
    cfg.pop("_comment"); arm.pop("_comment")
    assert cfg == arm


def test_entry_points_default_to_the_submission_config():
    for name in ("run", "preprocess"):
        assert "configs/the_chosen_one.json" in (ENGINE / name).read_text()
