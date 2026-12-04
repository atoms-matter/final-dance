"""A tiny stand-in for a DINOv2 ViT, for the CPU self-check only: same attributes, a fixed random patch projection, no attention."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)


class _Mlp(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, d), nn.Linear(d, d)


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn, self.mlp = _Attn(d), _Mlp(d)

    def forward(self, t):
        return t + 0 * self.attn.qkv(t)[..., :t.shape[-1]] + 0 * self.mlp.fc2(self.mlp.fc1(t))


class FakeHeads:
    """Stands in for coarse.rankers.descriptors.Heads: two small descriptors pooled from the shared blocks' tokens."""

    def __init__(self, ext):
        self.ext = ext

    @torch.no_grad()
    def __call__(self, x):
        t = self.ext.trunk(x)[:, 1:]
        h = x.shape[2] // self.ext.cell
        g = t.transpose(1, 2).reshape(len(x), -1, h, h)
        pool = lambda k: F.normalize(F.adaptive_avg_pool2d(g, k).flatten(1), dim=-1)
        return pool(6), pool(3)


class FakeViT(nn.Module):
    num_register_tokens = 0

    def __init__(self, d=64, depth=9):
        super().__init__()
        torch.manual_seed(0)
        self.pe = nn.Conv2d(3, d, 14, 14)
        with torch.no_grad():  # zero-mean filters: a linear net would otherwise read the crop's brightness augmentation as content
            self.pe.weight -= self.pe.weight.mean((1, 2, 3), keepdim=True)
        self.blocks = nn.ModuleList(_Block(d) for _ in range(depth))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))

    def prepare_tokens_with_masks(self, x):
        t = self.pe(x).flatten(2).transpose(1, 2)
        return torch.cat((self.cls.expand(len(t), -1, -1), t), 1)
