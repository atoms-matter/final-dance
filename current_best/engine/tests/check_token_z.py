"""Self-check of coarse.token_z (cfg log_tok_z, logging only) on a synthetic score map (no map, no models):
- a spot on the peak gets a high z and its own position as the best position;
- a spot outside the crop gets None;
- a spot off the peak but within its half-width finds the peak (max-pool over the square), with a lower z than the 1-cell pool
  because the background is standardised over areas of the same size.

  python tests/check_token_z.py      -> "check_token_z ok"
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nadirx.coarse import token_z  # noqa: E402

H = W = 101
s = 10.0
yy, xx = torch.meshgrid(5000 - torch.arange(H) * s, 1000 + torch.arange(W) * s, indexing="ij")
allow = torch.hypot(xx - 1500, yy - 4500) <= 500
torch.manual_seed(42)
S = torch.randn(H, W) * 0.01
S[30, 70] = 1.0
S[0, 0] = float("nan")
peak = [float(xx[30, 70]), float(yy[30, 70])]
out, bg = token_z((S, xx, yy, allow, s), {"pt": ([tuple(peak), (1500.0, 4500.0), (99999.0, 0.0)], s),
                                         "tile": ([(peak[0] + 40, peak[1] - 40)], 50.0)})
assert out["pt"][0][0] > 20 and out["pt"][0][1:] == peak, out
assert out["pt"][1] is not None and abs(out["pt"][1][0]) < 3, out
assert out["pt"][2] is None, out
assert out["tile"][0][1:] == peak and 0 < out["tile"][0][0] < out["pt"][0][0], out
assert set(bg) == {10.0, 50.0} and bg[50.0][2] == 5, bg
print("check_token_z ok")
