"""Stage 6 trained backbone test (16 Nov, user: "replace the ResNet with something that focuses on patterns / edges, e.g. DINO" -> verify first).
LoFTR's coarse features come from a swapped source through a small TRAINED adapter; LoFTR's coarse transformer (init s250) is trained on top.
Both arms are identical except the feature source, so the comparison isolates the backbone:
  resnet: the frozen ResNet-FPN coarse map (1/8, 256-d)          -> adapter -> transformer
  dino:   frozen DINOv2-B block-9 value tokens with the production thermal<->map LoRA (the coarse stage's tokens), the image resized to
          14 px per LoFTR cell, so the token grid IS LoFTR's 1/8 grid (768-d) -> adapter -> transformer
The fine branch keeps the frozen ResNet fine map in both arms (the pipeline's brute force uses coarse features only).
DINO is held outside the module tree (no parameters, not in the state dict, never trained)."""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

LORA = "/scratch/yashm.iitp/full_v/repo_merged/token-search-final/ckpt.pt"
_DINO = {}


def dino(dev="cuda"):
    if "x" not in _DINO:
        sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/repo_bench")
        torch.hub.set_dir("/scratch/yashm.iitp/full_v/weights/torch/hub")
        import coarse.rankers.dino_tokens as PL
        _DINO["x"] = PL.Dino("dinov2_vitb14", ["v9"], dev, lora=LORA)
    return _DINO["x"]


BYPASS = False   # 25 Nov height switch (set per frame by ir_engine when NADIR_ADAPTER_MAX_ALT is set)


class Adapter(nn.Module):
    """GroupNorm -> 1x1 conv to 256 -> + 3x3 conv residual (local context): the same block for both feature sources."""

    def __init__(self, cin, cout=256, ctx=True):
        super().__init__()
        self.norm = nn.GroupNorm(1, cin)
        self.proj = nn.Conv2d(cin, cout, 1)
        self.ctx = nn.Conv2d(cout, cout, 3, padding=1) if ctx else None   # 22 Nov: ctx=False = per-cell only (kind "resnet1x1"): no neighbour mixing

    def forward(self, x):
        x = self.proj(self.norm(x))
        return x if self.ctx is None else x + self.ctx(F.gelu(x))


class SwapBB(nn.Module):
    def __init__(self, resnet, kind):
        super().__init__()
        assert kind in ("resnet", "resnet1x1", "dino"), kind
        self.resnet, self.kind = resnet, kind
        self.adapter = Adapter(768 if kind == "dino" else 256, ctx=(kind != "resnet1x1"))
        if kind == "dino":
            dino()

    def forward(self, x):
        if BYPASS:   # 25 Nov height switch: the frozen backbone's own features (with a frozen s250 base this is exactly s250)
            with torch.no_grad():
                return self.resnet(x)
        with torch.no_grad():
            fc, ff = self.resnet(x)
            if self.kind == "dino":
                hc, wc = fc.shape[2:]
                xi = F.interpolate(x.float(), size=(hc * 14, wc * 14), mode="bilinear", align_corners=False)
                src = dino()((xi.clamp(0, 1) * 255).round().to(torch.uint8))["v9"]      # (B, 768, hc, wc)
            else:
                src = fc
        return self.adapter(src.float()).to(fc.dtype), ff


def wrap(model, kind):
    model.backbone = SwapBB(model.backbone, kind).to(next(model.parameters()).device)
    return model
