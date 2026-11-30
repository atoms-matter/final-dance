"""Item 3 tests (22 Nov). a: fresh add_bottleneck == base on 3 dev pairs (coarse confidence matrix and matches); c: smoke checkpoints reload 0 / 0 and only .bna_ / lora targets changed.
  test_bna.py a | c SMOKE_BNA_CKPT SMOKE_LORA_CKPT"""
import os, sys, pickle
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hif_exp3 as E3, arch_mods as AM
S250 = "/scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt"
if sys.argv[1] == "a":
    P = pickle.load(open("/scratch/yashm.iitp/hif_fine_v1/stage0/dev_pairs.pkl", "rb"))[:3]
    m, T = E3.load(S250); m = m.cuda().eval()
    before = [E3.forward(m, T, p["img0"], p["img1"]) for p in P]
    AM.add_bottleneck(m, 64); m.cuda()
    after = [E3.forward(m, T, p["img0"], p["img1"]) for p in P]
    for i, (b, a) in enumerate(zip(before, after)):
        print("pair %d: matches %d / %d | conf max |diff| %.3g | mk0 equal %s mk1 equal %s" % (i, len(b[0]), len(a[0]), float((b[3] - a[3]).abs().max()), np.array_equal(b[0], a[0]), np.array_equal(b[1], a[1])))
else:
    base = torch.load(S250, map_location="cpu", weights_only=False); base = {k.replace("matcher.", ""): v for k, v in base.get("state_dict", base).items()}
    for name, ck, want in (("bna", sys.argv[2], ".bna_"), ("lora", sys.argv[3], None)):
        sd = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
        changed = [k for k in sd if k in base and sd[k].shape == base[k].shape and sd[k].dtype.is_floating_point and not torch.equal(sd[k], base[k])]
        new = [k for k in sd if k not in base]
        print(name, "| keys", len(sd), "new", len(new), "(all .bna_: %s)" % all(".bna_" in k for k in new), "| changed vs s250:", len(changed), sorted({k.split(".")[-2] for k in changed})[:8])
        import hif_cmp as HC
        m, T = HC.load_any(ck)   # the scorer's loader (hif_cmp): prints BNA load rank / missing / unexpected
        print(name, "loaded via match_minima; layers patched:", sum(hasattr(l, "bna_attn") for l in m.loftr_coarse.layers))
