import torch
import torch.nn.functional as F

from cuda_ops import v2_loftr


class Handle:

    def __init__(self, model):
        self.model, self.fallbacks = model, 0


class _Weights:

    def __init__(self):
        self.cache = {}

    def get(self, key, *ws):
        sig = tuple((w.data_ptr(), w._version) for w in ws)
        hit = self.cache.get(key)
        if hit is None or hit[0] != sig:
            hit = (sig, torch.cat([w.detach() for w in ws], 0).contiguous())
            self.cache[key] = hit
        return hit[1]


def _layer_forward(lay, h):
    orig = lay.forward
    W = _Weights()
    C, nhead = lay.q_proj.in_features, lay.nhead

    def forward(x, source, x_mask=None, source_mask=None):
        K = v2_loftr.ops(x.device)
        params = (lay.q_proj.weight, lay.merge.weight, lay.norm1.weight, lay.norm2.weight)
        ok = (K is not None and not lay.training and x_mask is None and source_mask is None and x.dim() == 3 and x.size(2) == C and C <= 256
              and lay.dim in (16, 32) and type(lay.attention).__name__ == "LinearAttention" and x.dtype in (torch.float32, torch.float16)
              and source.dtype == x.dtype and all(p.dtype == torch.float32 for p in params)
              and not (torch.is_grad_enabled() and (x.requires_grad or source.requires_grad or any(p.requires_grad for p in params))))
        if not ok:
            h.fallbacks += 1
            return orig(x, source, x_mask, source_mask)
        N, L, _ = x.shape
        S = source.size(1)
        if source is x:
            qkv = F.linear(x, W.get("qkv", lay.q_proj.weight, lay.k_proj.weight, lay.v_proj.weight))
            q, k, v = qkv[..., :C], qkv[..., C:2 * C], qkv[..., 2 * C:]
        else:
            q = lay.q_proj(x)
            kv = F.linear(source, W.get("kv", lay.k_proj.weight, lay.v_proj.weight))
            k, v = kv[..., :C], kv[..., C:]
        if q.dtype not in (torch.float32, torch.float16) or k.dtype != q.dtype:
            h.fallbacks += 1
            return orig(x, source, x_mask, source_mask)
        D = lay.dim
        try:
            attn = K.attention(q.view(N, L, nhead, D), k.view(N, S, nhead, D), v.view(N, S, nhead, D), lay.attention.eps)
        except AssertionError:
            h.fallbacks += 1
            return orig(x, source, x_mask, source_mask)
        msg = lay.merge(attn)
        if msg.dtype not in (torch.float32, torch.float16):
            h.fallbacks += 1
            return orig(x, source, x_mask, source_mask)
        x32 = (x if x.dtype == torch.float32 else x.float()).contiguous().view(N * L, C)
        msg = msg.contiguous().view(N * L, C)
        cat = K.ln_cat(x32, msg, lay.norm1.weight, lay.norm1.bias, lay.norm1.eps, msg.dtype == torch.float16)
        m2 = lay.mlp(cat).contiguous()
        return K.ln_add(x32, m2, lay.norm2.weight, lay.norm2.bias, lay.norm2.eps).view(N, L, C)

    return forward


def install(model):
    h = Handle(model)
    for tr in (model.loftr_coarse, model.loftr_fine):
        for lay in tr.layers:
            lay.forward = _layer_forward(lay, h)
    return h
