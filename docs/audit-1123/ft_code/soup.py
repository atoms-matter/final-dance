"""Uniform weight average ("model soup") of checkpoints of ONE training run (same init, same trained tensors). Float tensors averaged; integer buffers
(e.g. batch-norm num_batches_tracked) taken from the first; refuses if the key sets differ. Backbone batch-norm statistics are frozen in training, so identical in every ckpt.
  soup.py OUT.ckpt IN1.ckpt IN2.ckpt ..."""
import sys, torch
out, ins = sys.argv[1], sys.argv[2:]
S = [torch.load(f, map_location="cpu", weights_only=False)["state_dict"] for f in ins]
assert all(set(s) == set(S[0]) for s in S), "key sets differ"
avg = {k: (sum(s[k].float() for s in S) / len(S)).to(S[0][k].dtype) if S[0][k].dtype.is_floating_point else S[0][k] for k in S[0]}
torch.save({"state_dict": avg}, out); print("soup of", len(ins), "->", out)
