"""Trainable BoQ path for the local BoQ test, built from coarse-pipeline's Heads so training and scoring run the same network.

first = the first block this model owns (0-based). Blocks before it run through the shared ext.trunk, so first=7 keeps the
blocks 1-7 sharing. LoRA goes on qkv, proj, fc1, fc2 of `lora_from` onward and starts at zero, so an untrained model equals BoQ.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from coarse.rankers.dino_tokens import SHARED_BLOCKS
from coarse.rankers.descriptors import BOQ_FIRST_TRAINED


class Lora(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.down, self.up = nn.Linear(base.in_features, r, bias=False), nn.Linear(r, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.base.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


class TrainedBoQ(nn.Module):
    def __init__(self, ext, heads, first=SHARED_BLOCKS, lora_from=8, r=8, alpha=16, grad_ckpt=False):
        super().__init__()
        assert first <= SHARED_BLOCKS
        self.ext, self.first, self.lora_from, self.r, self.alpha, self.grad_ckpt = [ext], first, lora_from, r, alpha, grad_ckpt
        self.stem = copy.deepcopy(ext.net) if first == 0 else None       # patch and position embedding, only when training from block 1
        if self.stem is not None:
            del self.stem.blocks
            self.stem.requires_grad_(False)
        stock = [copy.deepcopy(ext.net.blocks[i]) for i in range(first, BOQ_FIRST_TRAINED)]
        self.blocks = nn.ModuleList(stock + [copy.deepcopy(b) for b in heads.boq_blocks]).requires_grad_(False)
        self.head = copy.deepcopy(heads.boq).requires_grad_(True)
        for i, blk in enumerate(self.blocks):
            if first + i >= lora_from:
                blk.attn.qkv, blk.attn.proj = Lora(blk.attn.qkv, r, alpha), Lora(blk.attn.proj, r, alpha)
                blk.mlp.fc1, blk.mlp.fc2 = Lora(blk.mlp.fc1, r, alpha), Lora(blk.mlp.fc2, r, alpha)

    def forward(self, x):
        """Normalised image (B, 3, 322, 322) -> BoQ descriptor, unit length."""
        ext = self.ext[0]
        with torch.autocast("cuda", enabled=x.device.type == "cuda"):
            if self.first:
                with torch.no_grad():
                    t = ext.trunk(x)
            else:
                t = ext.net.prepare_tokens_with_masks(x)
            for blk in self.blocks:
                t = checkpoint(blk, t, use_reentrant=False) if self.grad_ckpt and self.training else blk(t)
            B, _, C = t.shape
            h = x.shape[2] // ext.cell
            q = self.head(t[:, 1:].permute(0, 2, 1).reshape(B, C, h, h))
        return F.normalize(q.float(), dim=-1)

    def trained(self):
        return {k: v for k, v in self.state_dict().items() if ".down." in k or ".up." in k or k.startswith("head.")}

    def wise(self, start_head, mix):
        """WiSE: start + mix x (trained - start). The LoRA start is zero, so its update is scaled through `up`."""
        with torch.no_grad():
            for n, p in self.named_parameters():
                if ".up." in n:
                    p.mul_(mix)
                elif n.startswith("head."):
                    p.copy_(start_head[n[5:]].to(p) + mix * (p - start_head[n[5:]].to(p)))
