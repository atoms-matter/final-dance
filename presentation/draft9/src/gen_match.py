"""Runs the Thermal-SAT base on the example frame: four 640 x 480 windows of its map crop, coarse mutual matches, RANSAC at 8 px."""
import sys, json; sys.path.insert(0, "/home/obliviontrek/MINIMA")
import numpy as np, torch, cv2
from copy import deepcopy
from third_party.LoFTR_minima.src.loftr import LoFTR, default_cfg
z = np.load(sys.argv[1], allow_pickle=True); q, valid, crop = z["q"], z["valid"], z["crop"]
c = deepcopy(default_cfg); c["coarse"]["temp_bug_fix"] = True; c["match_coarse"]["thr"] = 0.0; c["match_coarse"]["border_rm"] = 0
m = LoFTR(config=c); sd = torch.load(sys.argv[2], map_location="cpu", weights_only=False); sd = sd.get("state_dict", sd); print(m.load_state_dict(sd, strict=False)); m = m.eval().cuda()
Q = np.zeros((416, 408), np.uint8); Q[:409, :404] = np.where(valid, q, 0)
out = []
for k, (x, y) in enumerate([(0, 0), (255, 0), (0, 415), (255, 415)]):
    w = crop[y:y + 480, x:x + 640]; b = {"image0": torch.from_numpy(Q)[None, None].float().cuda() / 255, "image1": torch.from_numpy(w.copy())[None, None].float().cuda() / 255}
    with torch.no_grad():
        # coarse stage only, as served
        f0, _ = m.backbone(b["image0"]); f1, _ = m.backbone(b["image1"]); h0, w0 = f0.shape[2:]; h1, w1 = f1.shape[2:]
        from einops import rearrange
        a0 = rearrange(m.pos_encoding(f0), "n c h w -> n (h w) c"); a1 = rearrange(m.pos_encoding(f1), "n c h w -> n (h w) c"); a0, a1 = m.loftr_coarse(a0, a1)
        a0, a1 = a0 / a0.shape[-1] ** .5, a1 / a1.shape[-1] ** .5; s = torch.einsum("lc,sc->ls", a0[0], a1[0]) / .1
        vm = torch.from_numpy(cv2.resize(valid.astype(np.uint8), (404, 409))).float(); V = torch.zeros(416, 408); V[:409, :404] = vm; vt = torch.nn.functional.avg_pool2d(V[None, None], 8)[0, 0].reshape(-1).cuda() > .9
        conf = s.softmax(0) * s.softmax(1); conf[~vt] = 0; j = conf.argmax(1); i = conf.argmax(0); L = torch.arange(len(j)).cuda(); mu = (i[j] == L) & vt & (conf[L, j] > 0)
        l = L[mu].cpu().numpy(); r = j[mu].cpu().numpy()
    p0 = np.c_[l % w0, l // w0] * 8.0 + 0; p1 = np.c_[r % w1, r // w1] * 8.0 + [x, y]
    cv2.setRNGSeed(0); H, msk = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, 8.0, maxIters=10000, confidence=.9999); msk = msk.ravel() > 0; print("window", k + 1, "matches", len(p0), "inliers", int(msk.sum()))
    # what one photo patch looks like to the matcher: its similarity to every patch of the window
    heat = {}
    if k == 2:
        ins = np.nonzero(msk)[0]; sel = [ins[int(len(ins) * f)] for f in (.2, .45, .62, .85)]
        for n, a in enumerate(sel): heat[n] = (p0[a].tolist(), p1[a].tolist(), s[l[a]].softmax(0).reshape(h1, w1).cpu().numpy())
        np.savez("heat.npz", p0=[heat[n][0] for n in heat], p1=[heat[n][1] for n in heat], h=[heat[n][2] for n in heat])
    out.append({"x": x, "y": y, "p0": p0.tolist(), "p1": p1.tolist(), "in": msk.astype(int).tolist(), "H": H.tolist()})
json.dump(out, open("match.json", "w"))
