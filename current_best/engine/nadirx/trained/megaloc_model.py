"""Trainable MegaLoc photo side for ML-1, built from coarse-pipeline's Heads so training and scoring run the same network.

Blocks 1-7 run through the shared ext.trunk. This model owns copies of MegaLoc's blocks 8-12, its norm and its aggregator. LoRA goes on
qkv, proj, fc1, fc2 of blocks 8-12 and starts at zero, and the aggregator's small parts train from their released values, so an
untrained model equals MegaLoc. The final linear layer stays frozen.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

TRAINED = ("agg.token_features", "agg.cluster_features", "agg.score", "agg.dust_bin")


class Lora(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.down, self.up = nn.Linear(base.in_features, r, bias=False), nn.Linear(r, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.base.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


class TrainedMegaLoc(nn.Module):
    def __init__(self, ext, heads, r=8, alpha=16, grad_ckpt=False):
        super().__init__()
        self.ext, self.r, self.alpha, self.grad_ckpt = [ext], r, alpha, grad_ckpt
        self.blocks = copy.deepcopy(heads.mega_blocks).requires_grad_(False)
        self.norm = copy.deepcopy(heads.norm).requires_grad_(False)
        self.mega = copy.deepcopy(heads.mega).requires_grad_(False)
        for blk in self.blocks:
            blk.attn.qkv, blk.attn.proj = Lora(blk.attn.qkv, r, alpha), Lora(blk.attn.proj, r, alpha)
            blk.mlp.fc1, blk.mlp.fc2 = Lora(blk.mlp.fc1, r, alpha), Lora(blk.mlp.fc2, r, alpha)
        for n, p in self.mega.named_parameters():
            p.requires_grad_(n.startswith(TRAINED))

    def forward(self, x):
        """Normalised image (B, 3, 322, 322) -> MegaLoc descriptor, unit length."""
        ext = self.ext[0]
        with torch.autocast("cuda", enabled=x.device.type == "cuda"):
            with torch.no_grad():
                t = ext.trunk(x)
            for blk in self.blocks:
                t = checkpoint(blk, t, use_reentrant=False) if self.grad_ckpt and self.training else blk(t)
            t = self.norm(t)
            B, _, C = t.shape
            h = x.shape[2] // ext.cell
            q = self.mega(t[:, 1:].reshape(B, h, h, C).permute(0, 3, 1, 2), t[:, 0])
        return F.normalize(q.float(), dim=-1)

    def trained(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in names}
