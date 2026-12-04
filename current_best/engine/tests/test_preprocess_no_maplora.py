"""The submission configs set maplora "none". Preprocessing must read that as "no adapter", not as a file named none."""
import json
from pathlib import Path

from nadirx import config as C
from nadirx import preprocess as P

ENGINE = Path(__file__).resolve().parents[1]


def test_submission_config_disables_maplora_in_preprocessing():
    c = C.load(str(ENGINE / "configs" / "the_chosen_one_final.json"))
    assert c["maplora"] == "none" and P._maplora(C.models(c)) is None


def test_a_real_checkpoint_is_kept():
    assert P._maplora(dict(maplora="/x/ckpt.pt")) == "/x/ckpt.pt"


def test_both_network_loads_use_the_helper():
    assert 'lora=models["maplora"]' not in (ENGINE / "nadirx" / "preprocess.py").read_text()
