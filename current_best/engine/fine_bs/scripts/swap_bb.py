import torch
import torch.nn as nn
import torch.nn.functional as F

BYPASS = False


class Adapter(nn.Module):

    def __init__(self, cin, cout=256, ctx=True):
        super().__init__()
        self.norm = nn.GroupNorm(1, cin)
        self.proj = nn.Conv2d(cin, cout, 1)
        self.ctx = nn.Conv2d(cout, cout, 3, padding=1) if ctx else None

    def forward(self, x):
        x = self.proj(self.norm(x))
        return x if self.ctx is None else x + self.ctx(F.gelu(x))


class SwapBB(nn.Module):
    def __init__(self, resnet, kind):
        super().__init__()
        assert kind in ("resnet", "resnet1x1"), kind
        self.resnet, self.kind = resnet, kind
        self.adapter = Adapter(256, ctx=(kind != "resnet1x1"))

    def forward(self, x):
        if BYPASS:
            with torch.no_grad():
                return self.resnet(x)
        with torch.no_grad():
            fc, ff = self.resnet(x)
        return self.adapter(fc.float()).to(fc.dtype), ff


def wrap(model, kind):
    model.backbone = SwapBB(model.backbone, kind).to(next(model.parameters()).device)
    return model
