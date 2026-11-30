"""Stage 6 / training-batch architecture switches for MINIMA-LoFTR's coarse transformer (17 Nov 2026).
- set_coarse_attention(model, "full"): exact softmax attention in every coarse layer, via torch scaled_dot_product_attention (memory-efficient /
  flash kernels; LoFTR's own FullAttention materialises the L x S matrix and cannot run at ~5-7 k tokens). No parameters change, so any
  checkpoint loads; the switch must be applied at load time too (engine: env NADIR_COARSE_ATTN=full, see match_minima.load_matcher).
- add_lora(model, r): LoRA on q / k / v / merge of every coarse layer (base weights frozen by the caller).
- export_sd(sd): merges LoRA into plain weights, so a saved checkpoint has the stock key set and every existing loader reads it."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SDPAAttention(nn.Module):
    """Same contract as LoFTR's FullAttention: queries [N, L, H, D], keys / values [N, S, H, D], masks [N, L] / [N, S] -> [N, L, H, D]."""

    def forward(self, queries, keys, values, q_mask=None, kv_mask=None):
        q, k, v = (t.transpose(1, 2) for t in (queries, keys, values))          # [N, H, *, D]
        am = kv_mask[:, None, None, :].bool() if kv_mask is not None else None   # True = attend
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=am)              # softmax(q k^T / sqrt(D)) v, as FullAttention
        if q_mask is not None:
            out = out * q_mask[:, None, :, None].to(out.dtype)
        return out.transpose(1, 2).contiguous()


def set_coarse_attention(model, kind):
    if kind in (None, "", "linear"):
        return model
    assert kind == "full", kind
    for layer in model.loftr_coarse.layers:
        layer.attention = SDPAAttention()
    return model


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha=None):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))   # B = 0: the model starts exactly at the base
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.register_buffer("lora_scale", torch.tensor(float(alpha or r) / r))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.lora_scale


def add_lora(model, r, names=("q_proj", "k_proj", "v_proj", "merge")):
    for layer in model.loftr_coarse.layers:
        for nm in names:
            setattr(layer, nm, LoRALinear(getattr(layer, nm), r))
    return model


def export_sd(sd):
    """state dict -> plain stock-architecture state dict (LoRA merged: W = W0 + scale * B @ A)."""
    out = dict(sd)
    for k in [k for k in sd if k.endswith(".lora_A")]:
        p = k[:-len(".lora_A")]
        W = sd[p + ".base.weight"].float() + sd[p + ".lora_scale"].float() * (sd[p + ".lora_B"].float() @ sd[p + ".lora_A"].float())
        out[p + ".weight"] = W.to(sd[p + ".base.weight"].dtype)
        for s in (".base.weight", ".lora_A", ".lora_B", ".lora_scale"):
            out.pop(p + s, None)
    return out


class Bottleneck(nn.Module):
    """22 Nov item 3: residual bottleneck adapter y = x + up(GELU(down(x))); up ZERO-initialised, so a fresh model equals its base exactly."""
    def __init__(self, d, r):
        super().__init__()
        self.down = nn.Linear(d, r); self.up = nn.Linear(r, d)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(F.gelu(self.down(x)))


def _bna_forward(self, x, source, x_mask=None, source_mask=None):
    """MINIMA LoFTREncoderLayer.forward with bna_attn after merge (before norm1) and bna_mlp after mlp (before norm2); otherwise unchanged."""
    bs = x.size(0)
    query = self.q_proj(x).view(bs, -1, self.nhead, self.dim)
    key = self.k_proj(source).view(bs, -1, self.nhead, self.dim)
    value = self.v_proj(source).view(bs, -1, self.nhead, self.dim)
    message = self.attention(query, key, value, q_mask=x_mask, kv_mask=source_mask)
    message = self.merge(message.view(bs, -1, self.nhead * self.dim))
    message = self.norm1(self.bna_attn(message))
    message = self.mlp(torch.cat([x, message], dim=2))
    message = self.norm2(self.bna_mlp(message))
    return x + message


def add_bottleneck(model, r=64):
    """Bottleneck adapters (keys .bna_attn. / .bna_mlp.) in every coarse layer; base keys unchanged."""
    import types
    for layer in model.loftr_coarse.layers:
        d = layer.merge.out_features
        dev = layer.merge.weight.device
        layer.bna_attn = Bottleneck(d, r).to(dev); layer.bna_mlp = Bottleneck(d, r).to(dev)
        layer.forward = types.MethodType(_bna_forward, layer)
    return model


def bna_rank(sd):
    """rank r of a checkpoint's bottleneck adapters (0 = none)."""
    k = [k for k in sd if ".bna_attn.down.weight" in k]
    return int(sd[k[0]].shape[0]) if k else 0
