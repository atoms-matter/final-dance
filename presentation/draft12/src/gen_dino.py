"""Real token search for the deck: DINOv2 ViT-B/14 (stock), value features of block 9, a dev2 photo
correlated over 4 x 4 km of the dev2 map. Writes dino.npz (similarity surface, PCA colours)."""
import numpy as np, torch, torch.nn.functional as F, sys
d = np.load("in.npz"); M, q, valid = d["map"], d["q"], d["valid"]
m = torch.hub.load("/home/obliviontrek/.cache/torch/hub/facebookresearch_dinov2_main", "dinov2_vitb14", source="local").cuda().eval()
out = {}
m.blocks[8].attn.qkv.register_forward_hook(lambda mod, i, o: out.__setitem__("v", o[..., 1536:]))
mean, std = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1).cuda(), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1).cuda()
@torch.no_grad()
def feat(x):
    h, w = x.shape[-2] // 14, x.shape[-1] // 14
    with torch.autocast("cuda", torch.float16):
        m.forward_features((x.cuda().float()[:, None].repeat(1, 3, 1, 1) / 255 - mean) / std)
    return out["v"][:, 1:].float().permute(0, 2, 1).reshape(len(x), 768, h, w)
n = (M.shape[0] - 154) // 168; G = torch.zeros(768, n * 12, n * 12, dtype=torch.float16)
wins = [(i, j) for i in range(n) for j in range(n)]
for k in range(0, len(wins), 24):
    b = wins[k:k + 24]; f = feat(torch.stack([torch.from_numpy(M[i * 168:i * 168 + 322, j * 168:j * 168 + 322]) for i, j in b]))
    for (i, j), t in zip(b, f): G[:, i * 12:i * 12 + 12, j * 12:j * 12 + 12] = t[:, 5:17, 5:17].half().cpu()
print("map tokens", G.shape)
samp = G[:, ::4, ::4].float().reshape(768, -1).T; mu = samp.mean(0); U, Sv, V = torch.pca_lowrank(samp - mu, 128, center=False)
def red(t): return F.normalize(torch.einsum("chw,cd->dhw", t.float() - mu[:, None, None], V), dim=0)
g = torch.cat([red(G[:, a:a + 48]) for a in range(0, G.shape[1], 48)], 1)
H = q.shape[0] // 14 * 14; Wd = q.shape[1] // 14 * 14; vm = F.avg_pool2d(torch.from_numpy(valid[:H, :Wd].astype(np.float32))[None, None], 14)[0, 0] > .95
best = None
for inv in (0, 1):
    x = q[:H, :Wd].astype(np.float32); x = 255 - x if inv else x; x[~valid[:H, :Wd]] = x[valid[:H, :Wd]].mean()
    f = red(feat(torch.from_numpy(x)[None])[0].cpu()) * vm
    s = F.conv2d(g[None].cuda(), f[None].cuda())[0, 0].cpu() / vm.sum()
    z = (s.max() - s.mean()) / s.std(); print("inverted" if inv else "as seen", "z", float(z), divmod(int(s.argmax()), s.shape[1]), s.shape)
    if best is None or z > best[0]: best = (float(z), s, f)
z, s, f = best; hh, ww = f.shape[1:]
# shared colours: first three principal directions, on both pictures
P = torch.cat([g[:3].reshape(3, -1), ], 1); lo, hi = P.quantile(.02, 1) if P.shape[1] < 16e6 else 0, P.quantile(.98, 1)
col = lambda t: ((t[:3] - lo[:, None, None]) / (hi - lo)[:, None, None]).clamp(0, 1).numpy()
np.savez("out.npz", s=s.numpy(), hw=(hh, ww), gcol=col(g), fcol=col(f), vm=vm.numpy())
