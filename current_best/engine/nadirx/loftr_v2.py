"""speed_v2: fused-kernel versions of MINIMA-LoFTR's transformer parts (kernels: cuda_ops/v2_loftr.cu, notes: docs/speed_v2/loftr.md).

    h = install(loftr_model, impl="fused_layer")        # patches the model's modules in place; h.restore() undoes it

The patches replace `forward` on the instances (as nadirx/fused_match.install does for CoarseMatching), so everything that calls
model.loftr_coarse / loftr_fine / fine_preprocess / fine_matching (LoFTR.forward, nadirx/fine_speed.QueryCacheMinima, its CUDA graphs) uses them. Every
patched forward falls back to the original for what it does not cover: training or grad, masks, a device without kernels (cuda_ops.v2_loftr.ops),
dtypes other than float32 / float16 activations with float32 weights, shapes the kernels do not take.

Original code: MINIMA third_party/LoFTR_minima/src/loftr/loftr_module/{linear_attention,transformer,fine_preprocess}.py and utils/fine_matching.py (a
reference copy is in tests/_ref_loftr/).
"""
import math

import torch
import torch.nn.functional as F

from cuda_ops import v2_loftr

VERSIONS = {
    "orig": ("exact", "unchanged torch modules (baseline)"),
    "fused_attn": ("exact", "LinearAttention.forward in 2 kernels (KV + Ksum, then phi(Q).KV / Z), or 1 for short sequences; fp32 and fp16 inputs"),
    "fused_layer": ("exact", "fused_attn + one q|k|v (self) or k|v (cross) projection GEMM, LayerNorm + concat in one kernel, LayerNorm + residual add in one"),
    "fused_fine": ("exact", "FineMatching in one kernel (similarity, softmax, expectation, std) + FinePreprocess without the unfolded map"),
    "all": ("exact", "fused_layer + fused_fine"),
}
# "exact" = same matches up to float rounding in fp32. Under fp16 autocast the fused paths accumulate and apply elu / LayerNorm in fp32 where the
# original rounds to fp16 in places, so values move by fp16 rounding; tests/check_loftr_v2.py reports it, the real-data A/B has not been run.


class Handle:
    """What install() did; restore() puts the original forwards back."""

    def __init__(self, model, impl):
        self.model, self.impl, self.saved, self.fallbacks = model, impl, [], 0

    def patch(self, obj, fn):
        self.saved.append((obj, obj.__dict__.get("forward")))
        obj.forward = fn

    def restore(self):
        for obj, old in reversed(self.saved):
            if old is None:
                obj.__dict__.pop("forward", None)
            else:
                obj.forward = old
        self.saved.clear()


def _attn_forward(att, h):
    orig = att.forward

    def forward(queries, keys, values, q_mask=None, kv_mask=None):
        K = v2_loftr.ops(queries.device)
        ok = (K is not None and not att.training and q_mask is None and kv_mask is None and queries.dim() == 4
              and queries.dtype in (torch.float32, torch.float16) and keys.dtype == values.dtype == queries.dtype
              and queries.shape[-1] in (16, 32) and not (torch.is_grad_enabled() and (queries.requires_grad or keys.requires_grad or values.requires_grad)))
        if ok:
            B, L, H, D = queries.shape
            try:
                return K.attention(queries, keys, values, att.eps).view(B, L, H, D)
            except AssertionError:       # a layout the kernels do not take
                pass
        h.fallbacks += 1
        return orig(queries, keys, values, q_mask, kv_mask)

    return forward


class _Weights:
    """Concatenated projection weights, rebuilt when a source weight changes."""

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
    """LoFTREncoderLayer.forward with fused projections, attention and element-wise parts. The merge and the two MLP Linears stay GEMMs (module calls,
    so autocast treats them as before)."""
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
        msg = lay.merge(attn)                                           # (N, L, C), half under autocast
        if msg.dtype not in (torch.float32, torch.float16):
            h.fallbacks += 1
            return orig(x, source, x_mask, source_mask)
        x32 = (x if x.dtype == torch.float32 else x.float()).contiguous().view(N * L, C)
        msg = msg.contiguous().view(N * L, C)
        cat = K.ln_cat(x32, msg, lay.norm1.weight, lay.norm1.bias, lay.norm1.eps, msg.dtype == torch.float16)
        m2 = lay.mlp(cat).contiguous()                                  # Linear, ReLU (in place), Linear
        return K.ln_add(x32, m2, lay.norm2.weight, lay.norm2.bias, lay.norm2.eps).view(N, L, C)

    return forward


def _pre_forward(fp, h):
    """FinePreprocess.forward: windows gathered straight from the fine feature maps, merge_feat split into its two halves so the coarse part is a
    per-match bias instead of a concatenated, repeated copy:  merge([f, rep(c)]) = f Wa^T + (c Wb^T) + bias."""
    orig = fp.forward
    W = _Weights()

    def forward(feat_f0, feat_f1, feat_c0, feat_c1, data):
        K = v2_loftr.ops(feat_f0.device)
        ok = (K is not None and not fp.training and fp.cat_c_feat and feat_f0.dim() == 4 and feat_f0.size(0) == 1 and feat_f0.dtype == feat_f1.dtype
              and feat_f0.dtype in (torch.float32, torch.float16) and data["b_ids"].shape[0] > 0 and feat_f0.size(1) == fp.d_model_f
              and not (torch.is_grad_enabled() and (feat_f0.requires_grad or feat_c0.requires_grad)))
        if ok:
            w, p = fp.W, fp.W // 2
            stride = data["hw0_f"][0] // data["hw0_c"][0]
            (hc0, wc0), (hc1, wc1) = (int(a) for a in data["hw0_c"]), (int(a) for a in data["hw1_c"])
            sizes = [((int(f.size(2)) + 2 * p - w) // stride + 1, (int(f.size(3)) + 2 * p - w) // stride + 1) for f in (feat_f0, feat_f1)]
            ok = sizes[0] == (hc0, wc0) and sizes[1] == (hc1, wc1)
        if not ok:
            h.fallbacks += 1
            return orig(feat_f0, feat_f1, feat_c0, feat_c1, data)
        data.update({"W": w})
        i_ids, j_ids = data["i_ids"], data["j_ids"]
        n, Cf = i_ids.numel(), fp.d_model_f
        G = torch.empty(2 * n, w * w, Cf, device=feat_f0.device, dtype=feat_f0.dtype)
        K.unfold_gather(feat_f0[0].contiguous(), i_ids.int(), G[:n], w, stride, p, sizes[0][1])
        K.unfold_gather(feat_f1[0].contiguous(), j_ids.int(), G[n:], w, stride, p, sizes[1][1])
        c = fp.down_proj(torch.cat([feat_c0[data["b_ids"], i_ids], feat_c1[data["b_ids"], j_ids]], 0))           # [2n, Cf]
        mw = fp.merge_feat.weight
        wa, wb = W.get("a", mw[:, :Cf]), W.get("b", mw[:, Cf:])
        out = F.linear(G.view(-1, Cf), wa, fp.merge_feat.bias).view(2 * n, w * w, Cf) + F.linear(c, wb)[:, None, :]
        return out[:n], out[n:]

    return forward


def _fine_forward(fm, h):
    orig = fm.forward

    def forward(feat_f0, feat_f1, data):
        K = v2_loftr.ops(feat_f0.device)
        M, WW, C = feat_f0.shape
        W = int(math.sqrt(WW))
        ok = (K is not None and not fm.training and M > 0 and W * W == WW and 2 <= W and WW <= 64 and C % 8 == 0 and C <= 256 and feat_f1.shape == feat_f0.shape
              and feat_f0.dtype in (torch.float32, torch.float16) and not (torch.is_grad_enabled() and (feat_f0.requires_grad or feat_f1.requires_grad)))
        if not ok:
            h.fallbacks += 1
            return orig(feat_f0, feat_f1, data)
        scale = data["hw0_i"][0] / data["hw0_f"][0]
        fm.M, fm.W, fm.WW, fm.C, fm.scale = M, W, WW, C, scale
        expec = K.fine_match(feat_f0.float().contiguous(), feat_f1.float().contiguous(), W, 1.0 / C ** .5)
        data.update({"expec_f": expec})
        fm.get_fine_match(expec[:, :2], data)

    return forward


def install(model, impl="fused_layer"):
    """Patch a MINIMA LoFTR model (modules loftr_coarse, loftr_fine, fine_preprocess, fine_matching) for `impl`, one of VERSIONS. -> Handle."""
    if impl not in VERSIONS:
        raise ValueError(f"impl must be one of {sorted(VERSIONS)}")
    h = Handle(model, impl)
    if impl == "orig":
        return h
    layer, attn, fine = impl in ("fused_layer", "all"), impl == "fused_attn", impl in ("fused_fine", "all")
    for tr in (model.loftr_coarse, model.loftr_fine):
        for lay in tr.layers:
            if layer:
                h.patch(lay, _layer_forward(lay, h))
            elif attn:
                h.patch(lay.attention, _attn_forward(lay.attention, h))
    if fine:
        h.patch(model.fine_preprocess, _pre_forward(model.fine_preprocess, h))
        h.patch(model.fine_matching, _fine_forward(model.fine_matching, h))
    return h
