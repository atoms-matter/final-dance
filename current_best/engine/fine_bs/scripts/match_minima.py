import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch


np.float = float
try:
    import kornia.utils.grid
except ImportError:
    import kornia.geometry.grid as _g
    sys.modules["kornia.utils.grid"] = _g


def load_matcher(repo, method, thr):
    os.chdir(repo)
    sys.path.insert(0, repo)
    from load_model import load_model
    path = os.environ["NADIR_MINIMA_CKPT"]
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    print("MATCHER_CKPT", os.path.abspath(path), "sha256", h, flush=True)
    args = SimpleNamespace(ckpt=path, thr=thr, ckpt2="large")
    sw = None
    sd_ = torch.load(path, map_location="cpu", weights_only=False)
    sd_ = sd_.get("state_dict", sd_)
    if any(k.startswith("backbone.adapter.") for k in sd_):
        sw = (sd_, "resnet" if "backbone.adapter.ctx.weight" in sd_ else "resnet1x1")
        args = SimpleNamespace(ckpt=os.environ["NADIR_SWAP_BASE"], thr=thr, ckpt2="large")
    m = load_model(method, args, use_path=False)
    if sw:
        import swap_bb
        model = m.__self__.model
        swap_bb.wrap(model, sw[1])
        r_ = model.load_state_dict(sw[0], strict=False)
        print("SWAP_LOADED", sw[1], "missing", len(r_.missing_keys), "unexpected", len(r_.unexpected_keys), flush=True)
    return m


def autocast_fp16(match):
    model = match.__self__.model
    fwd = model.forward

    def forward(*a, **k):
        with torch.autocast("cuda", dtype=torch.float16):
            return fwd(*a, **k)
    model.forward = forward


def minima_pairs(match, qc, tc, method):
    d = match(qc, tc)
    return d["mkpts0"].astype(np.float64), d["mkpts1"].astype(np.float64), np.asarray(d["mconf"])
