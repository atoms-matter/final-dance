"""BoQ and MegaLoc: one descriptor per image, the photo compared with map windows of about its own size.

The map side (the bank) uses the released models, not trained by us; in the final pipeline the photo side is our fine-tuned copies
(nadirx/trained, boq_main.pt / megaloc_main.pt; audit 5 Dec). Both start from DINOv2. Blocks 1-7 are identical to stock DINOv2, so they run once
for the two models and use the same weights as the token ranker (tools/pack_weights.py checks this):

  322 px image -> blocks 1-7 -+-> stock 8-9 -> trained 10-12 -> BoQ aggregator      -> BoQ descriptor
                              +-> trained 8-12 -> norm -> MegaLoc aggregator        -> MegaLoc descriptor

Once per map: Descriptors.write stores both descriptors of every window, for each window side, stepping a quarter of a side.
Per photo: Descriptors.locate reads only the windows near the rough position, one chunk at a time. The tested combination is the sum of the
two z-scored similarities ("desc"); each model's own answer is returned too.
"""
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from coarse.common import HIT_M, PRIOR_M
from coarse.photo import canvas_of, load_frame
from coarse.rankers.dino_tokens import BUILD_BATCH, SHARED_BLOCKS, Reads, peaks

WIN = 322
SIDES = (256, 512, 1024, 2048, 4096)    # window sides (m); a photo uses the one nearest its footprint
BOQ_FIRST_TRAINED = 9                   # counted from 0: blocks before this are stock DINOv2 in BoQ
STEP = 0.25                             # windows step this share of their side; 0.5 would take a quarter of the disk (34 GB against 135 GB), as on the Nano
CHUNK = 16                              # windows per chunk side on disk
N_OUT = 20


# ---- BoQ aggregator, from github.com/amaralibey/Bag-of-Queries src/boq.py ----
class BoQBlock(nn.Module):
    def __init__(self, in_dim, num_queries, nheads=8):
        super().__init__()
        self.encoder = nn.TransformerEncoderLayer(d_model=in_dim, nhead=nheads, dim_feedforward=4 * in_dim, batch_first=True, dropout=0.)
        self.queries = nn.Parameter(torch.randn(1, num_queries, in_dim))
        self.self_attn = nn.MultiheadAttention(in_dim, num_heads=nheads, batch_first=True)
        self.norm_q = nn.LayerNorm(in_dim)
        self.cross_attn = nn.MultiheadAttention(in_dim, num_heads=nheads, batch_first=True)
        self.norm_out = nn.LayerNorm(in_dim)

    def forward(self, x):
        x = self.encoder(x)
        q = self.queries.repeat(x.size(0), 1, 1)
        q = self.norm_q(q + self.self_attn(q, q, q)[0])
        out, _ = self.cross_attn(q, x, x)
        return x, self.norm_out(out)


class BoQ(nn.Module):
    def __init__(self, in_channels=768, proj_channels=384, num_queries=64, num_layers=2, row_dim=32):
        super().__init__()
        self.proj_c = nn.Conv2d(in_channels, proj_channels, kernel_size=3, padding=1)
        self.norm_input = nn.LayerNorm(proj_channels)
        self.boqs = nn.ModuleList([BoQBlock(proj_channels, num_queries, nheads=proj_channels // 64) for _ in range(num_layers)])
        self.fc = nn.Linear(num_layers * num_queries, row_dim)

    def forward(self, x):
        x = self.norm_input(self.proj_c(x).flatten(2).permute(0, 2, 1))
        outs = []
        for b in self.boqs:
            x, out = b(x)
            outs.append(out)
        return F.normalize(self.fc(torch.cat(outs, dim=1).permute(0, 2, 1)).flatten(1), p=2, dim=-1)


# ---- MegaLoc aggregator, from github.com/gmberton/MegaLoc megaloc_model.py ----
def log_otp_solver(log_a, log_b, M, num_iters=20, reg=1.0):
    M = M / reg
    u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)
    for _ in range(num_iters):
        u = log_a - torch.logsumexp(M + v.unsqueeze(1), dim=2).squeeze()
        v = log_b - torch.logsumexp(M + u.unsqueeze(2), dim=1).squeeze()
    return M + u.unsqueeze(2) + v.unsqueeze(1)


def get_matching_probs(S, dustbin_score=1.0, num_iters=3, reg=1.0):
    batch_size, m, n = S.size()
    S_aug = torch.empty(batch_size, m + 1, n, dtype=S.dtype, device=S.device)
    S_aug[:, :m, :n] = S
    S_aug[:, m, :] = dustbin_score
    norm = -torch.tensor(math.log(n + m), device=S.device)
    log_a, log_b = norm.expand(m + 1).contiguous(), norm.expand(n).contiguous()
    log_a[-1] = log_a[-1] + math.log(n - m)
    log_a, log_b = log_a.expand(batch_size, -1), log_b.expand(batch_size, -1)
    return log_otp_solver(log_a, log_b, S_aug, num_iters=num_iters, reg=reg) - norm


class FeatureAggregator(nn.Module):
    def __init__(self, num_channels=768, num_clusters=64, cluster_dim=256, token_dim=256, mlp_dim=512):
        super().__init__()
        self.token_features = nn.Sequential(nn.Linear(num_channels, mlp_dim), nn.ReLU(), nn.Linear(mlp_dim, token_dim))
        self.cluster_features = nn.Sequential(nn.Conv2d(num_channels, mlp_dim, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(mlp_dim, cluster_dim, 1))
        self.score = nn.Sequential(nn.Conv2d(num_channels, mlp_dim, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(mlp_dim, num_clusters, 1))
        self.dust_bin = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, t):
        f, p, t = self.cluster_features(x).flatten(2), self.score(x).flatten(2), self.token_features(t)
        p = torch.exp(get_matching_probs(p, self.dust_bin, 3))[:, :-1, :]
        return F.normalize(torch.cat([F.normalize(t, p=2, dim=-1), F.normalize(torch.einsum("bdn,bkn->bdk", f, p), p=2, dim=1).flatten(1)], dim=-1), p=2, dim=-1)


class MegaLocAggregator(nn.Module):
    def __init__(self, feat_dim=8448):
        super().__init__()
        self.agg = FeatureAggregator()
        self.linear = nn.Linear(64 * 256 + 256, feat_dim)

    def forward(self, x, t):
        return F.normalize(self.linear(self.agg(x, t)), p=2, dim=1)


class Heads(nn.Module):
    """Everything after the shared blocks. Weights come from tools/pack_weights.py."""

    def __init__(self, ext, folder, dev):
        super().__init__()
        self.ext = [ext]        # in a list so the shared network is not registered as part of this module
        net = ext.net
        b, m = (torch.load(Path(folder) / n, map_location="cpu") for n in ("boq_head.pt", "megaloc_head.pt"))
        self.boq_blocks = self._blocks(net, b, "backbone.dino.blocks.", BOQ_FIRST_TRAINED)
        self.mega_blocks = self._blocks(net, m, "backbone.blocks.", SHARED_BLOCKS)
        self.norm = copy.deepcopy(net.norm)
        self.norm.load_state_dict({k[len("backbone.norm."):]: v for k, v in m.items() if k.startswith("backbone.norm.")})
        self.boq, self.mega = BoQ(), MegaLocAggregator()
        self.boq.load_state_dict({k[len("aggregator."):]: v for k, v in b.items() if k.startswith("aggregator.")})
        self.mega.load_state_dict({k[len("aggregator."):]: v for k, v in m.items() if k.startswith("aggregator.")})
        self.to(dev).eval().requires_grad_(False)

    @staticmethod
    def _blocks(net, sd, prefix, first):
        out = nn.ModuleList(copy.deepcopy(net.blocks[i]) for i in range(first, len(net.blocks)))
        for i, blk in enumerate(out):
            p = f"{prefix}{first + i}."
            blk.load_state_dict({k[len(p):]: v for k, v in sd.items() if k.startswith(p)})
        return out

    @torch.no_grad()
    def forward(self, x):
        ext = self.ext[0]
        with torch.autocast("cuda", enabled=x.device.type == "cuda"):
            t = ext.trunk(x)
            b = t
            for blk in (*ext.net.blocks[SHARED_BLOCKS:BOQ_FIRST_TRAINED], *self.boq_blocks):
                b = blk(b)
            B, _, C = t.shape
            h = x.shape[2] // ext.cell
            qb = self.boq(b[:, 1:].permute(0, 2, 1).reshape(B, C, h, h))
            del b
            m = t
            for blk in self.mega_blocks:
                m = blk(m)
            m = self.norm(m)
            qm = self.mega(m[:, 1:].reshape(B, h, h, C).permute(0, 3, 1, 2), m[:, 0])
        return F.normalize(qb.float(), dim=-1), F.normalize(qm.float(), dim=-1)


class Descriptors:
    def __init__(self, ext, heads, dev):
        self.ext, self.heads, self.dev = ext, heads, dev

    def embed(self, a):
        """uint8 (B, 1, H, W) -> (BoQ (B, D1), MegaLoc (B, D2)), unit length."""
        x = F.interpolate(self.ext.prep(a.to(self.dev)), size=(WIN, WIN), mode="bilinear", antialias=True)
        return self.heads(x)

    @staticmethod
    def side_of(f):
        """Window side nearest the photo's footprint. shortcut: uses the true height in wrong-metadata runs, only matters right on a boundary."""
        cam = f["cam"]
        return min(SIDES, key=lambda s: abs(s - f["h"] * 2 * cam["cam_cx"] / ((cam["cam_fx"] + cam["cam_fy"]) / 2)))

    def write(self, d, scene, side, workers, log):
        """All windows of one side to disk, one band of CHUNK window rows at a time: boq_*.npy, mega_*.npy (fp16), ok_*.npy, meta.json."""
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        b, step = scene.b, side * STEP
        xs, ys = np.arange(b.left, b.right + 1e-6, step), np.arange(b.top, b.bottom - 1e-6, -step)
        rows, cols = len(ys), len(xs)
        xy = [(x - side / 2, y + side / 2) for y in ys for x in xs]    # top-left corners
        dl = torch.utils.data.DataLoader(Reads(scene, xy, WIN, side / WIN), batch_size=32, num_workers=workers, prefetch_factor=4 if workers else None)
        bb = bm = None
        ok, k = np.zeros((CHUNK, cols), bool), 0
        for a, v in dl:
            q = [self.embed(a[i:i + BUILD_BATCH]) for i in range(0, len(a), BUILD_BATCH)]
            qb, qm = (torch.cat([x[j] for x in q]).half().cpu().numpy() for j in (0, 1))
            if bb is None:
                bb, bm = np.zeros((CHUNK, cols, qb.shape[1]), np.float16), np.zeros((CHUNK, cols, qm.shape[1]), np.float16)
            good = (v.mean((1, 2, 3)) >= 0.5).numpy()
            for i in range(len(a)):
                r, c = divmod(k, cols)
                k += 1
                bb[r % CHUNK, c], bm[r % CHUNK, c], ok[r % CHUNK, c] = qb[i], qm[i], good[i]
                if c == cols - 1 and ((r + 1) % CHUNK == 0 or r + 1 == rows):
                    h = r % CHUNK + 1
                    for j in range(0, cols, CHUNK):
                        np.save(d / f"boq_{r // CHUNK}_{j // CHUNK}.npy", bb[:h, j:j + CHUNK])
                        np.save(d / f"mega_{r // CHUNK}_{j // CHUNK}.npy", bm[:h, j:j + CHUNK])
                        np.save(d / f"ok_{r // CHUNK}_{j // CHUNK}.npy", ok[:h, j:j + CHUNK])
        json.dump(dict(rows=rows, cols=cols, chunk=CHUNK, x0=float(xs[0]), y0=float(ys[0]), step=step, side=side), open(d / "meta.json", "w"))
        log(f"bank {side} m: {rows} x {cols} windows")

    def similarity(self, d, px, py, qb, qm):
        """Read the windows near (px, py) chunk by chunk. -> (BoQ similarity (H, W), MegaLoc similarity, window x, window y, near mask), or None."""
        d, dev = Path(d), self.dev
        m = json.load(open(d / "meta.json"))
        k, step, x0, y0 = m["chunk"], m["step"], m["x0"], m["y0"]
        radius = PRIOR_M + m["side"] / math.sqrt(2)
        i0, i1 = max(0, int((y0 - py - radius) / step) // k), min((m["rows"] - 1) // k, int((y0 - py + radius) / step) // k)
        j0, j1 = max(0, int((px - radius - x0) / step) // k), min((m["cols"] - 1) // k, int((px + radius - x0) / step) // k)
        if i1 < i0 or j1 < j0:
            return None
        H, W = min((i1 + 1) * k, m["rows"]) - i0 * k, min((j1 + 1) * k, m["cols"]) - j0 * k
        Sb, Sm, ok = torch.zeros(H, W, device=dev), torch.zeros(H, W, device=dev), torch.zeros(H, W, dtype=torch.bool, device=dev)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                o = torch.from_numpy(np.load(d / f"ok_{i}_{j}.npy")).to(dev)
                y, x = (i - i0) * k, (j - j0) * k
                ok[y:y + o.shape[0], x:x + o.shape[1]] = o
                for name, q, S in (("boq", qb, Sb), ("mega", qm, Sm)):
                    S[y:y + o.shape[0], x:x + o.shape[1]] = torch.from_numpy(np.load(d / f"{name}_{i}_{j}.npy")).to(dev).float() @ q
        xs = x0 + (j0 * k + torch.arange(W, device=dev)) * step
        ys = y0 - (i0 * k + torch.arange(H, device=dev)) * step
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return Sb, Sm, xx, yy, ok & (torch.hypot(xx - px, yy - py) <= radius)

    def locate(self, f, scene, bank, px, py, err_cfg=None, dyaw=0.0, dscale=1.0):
        """One photo against the bank folder of its map. -> {"boq" | "megaloc" | "desc": (spots best first, z)}.
        dyaw, dscale: correction to the reported heading and height; nadirx.coarse passes the sweep's winning dyaw with cfg desc_cfog_heading "sweep", else 0 (the reported heading)."""
        side = self.side_of(f)
        d = Path(bank) / str(side)
        none = {k: ([], -1e9) for k in ("boq", "megaloc", "desc")}
        canvas, _ = canvas_of(f, load_frame(f["path"], f["cam"]), scene.north_az(float(f["lat"]), float(f["lon"])), f["gsd"], self.ext.cell, err_cfg or {}, dyaw, dscale)
        qb, qm = self.embed(torch.from_numpy(canvas)[None, None])
        r = self.similarity(d, px, py, qb[0], qm[0])
        if r is None or int(r[4].sum()) < 2:
            return none
        Sb, Sm, xx, yy, near = r
        zs = lambda s: (s - s[near].mean()) / (s[near].std() + 1e-9)
        Sb, Sm = zs(Sb), zs(Sm)
        nms = max(1, int(HIT_M / (side * STEP)))
        out = {}
        for name, S in (("boq", Sb), ("megaloc", Sm), ("desc", Sb + Sm)):
            ix, iy, v = peaks(S, near, nms, N_OUT)
            z = float((v[0] - S[near].mean()) / S[near].std().clamp(min=1e-9))
            out[name] = [(float(xx[b, a]), float(yy[b, a])) for a, b in zip(ix.tolist(), iy.tolist())], z
        return out
