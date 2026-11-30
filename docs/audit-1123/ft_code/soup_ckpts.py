"""Uniform checkpoint soup (17 Nov, hypothesis: pair-level scores swing +-0.5 between checkpoints of one run; averaging the run's checkpoints
removes that noise). Averages every float tensor of the given checkpoints (same key set; adapter keys included), writes {'state_dict': ...}.
  soup_ckpts.py OUT CKPT1 CKPT2 ..."""
import sys, torch
sds = [torch.load(p, map_location="cpu", weights_only=False)["state_dict"] for p in sys.argv[2:]]
keys = set(sds[0])
assert all(set(s) == keys for s in sds), "checkpoints differ in keys"
out = {k: (sum(s[k].float() for s in sds) / len(sds)).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[0][k] for k in keys}
torch.save({"state_dict": out}, sys.argv[1]); print("soup of", len(sds), "->", sys.argv[1])
