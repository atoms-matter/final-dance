"""WiSE-FT weight blend (Stage 5 design): OUT = (1 - a) * BASE + a * TUNED for floating tensors (integer buffers from BASE). Both must share
the same tensor names and shapes (refuses otherwise).  wise.py OUT.ckpt BASE.ckpt TUNED.ckpt a"""
import sys, torch
out, pa, pb, a = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
ld = lambda p: (lambda d: d.get("state_dict", d))(torch.load(p, map_location="cpu", weights_only=False))
A, B = ld(pa), ld(pb)
assert set(A) == set(B) and all(A[k].shape == B[k].shape for k in A), "tensor names / shapes differ"
sd = {k: ((1 - a) * A[k].float() + a * B[k].float()).to(A[k].dtype) if A[k].dtype.is_floating_point else A[k] for k in A}
diff = sum(float((A[k].float() - B[k].float()).abs().sum()) for k in A if A[k].dtype.is_floating_point)
torch.save({"state_dict": sd}, out); print("wise a=%.2f -> %s  (total |base - tuned| %.1f)" % (a, out, diff))
