"""speed_v2 versions of the DINOv2 token search forward (V0 exact trim, V1 explicit-attention ONNX export + start-up gate).

  net = DinoV2(dino, impl="trim")           # dino: an existing coarse.rankers.dino_tokens.Dino
  out = net(x_uint8)                        # {facet: (B, C, h, w) float32}, the contract of Dino.__call__

Not built here (see docs/speed_v2/dino.md): sparse_fast, blank_merge, packed, int8_sq.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

VERSIONS = {
    "orig": ("exact", "Dino.__call__ unchanged (baseline)"),
    "trim": ("exact", "V0: block 9 computes only the requested q/k/v slice; block 8 computes queries, proj and MLP only at the needed cells"),
    "trt_explicit": ("changes", "V1: explicit matmul + softmax attention for blocks 1-8, ONNX export + start-up cosine gate (engine fp16 rounding)"),
}


class GateError(RuntimeError):
    pass


def explicit_attention(at, x):
    """DINOv2 Attention.forward written as q*scale @ k^T -> softmax -> @ v: no fused SDPA op for the exporter / TensorRT to see."""
    B, N, C = x.shape
    q, k, v = (t.transpose(1, 2) for t in torch.unbind(at.qkv(x).reshape(B, N, 3, at.num_heads, C // at.num_heads), 2))
    a = ((q * (C // at.num_heads) ** -0.5) @ k.transpose(-2, -1)).softmax(-1)
    return at.proj((a @ v).transpose(1, 2).reshape(B, N, C))


class ExplicitBlocks(nn.Module):
    """tokens (B, N, C) -> the `kind` part of block `last`'s qkv: same as nadirx.trt.DinoBlocks but attention is explicit matmul + softmax."""

    def __init__(self, vit, last=8, kind="v"):
        super().__init__()
        self.blocks = nn.ModuleList(vit.blocks[:last + 1])
        self.last, self.j = last, "qkv".index(kind)

    def forward(self, t):
        for blk in self.blocks[:self.last]:
            t = t + blk.ls1(explicit_attention(blk.attn, blk.norm1(t)))
            t = t + blk.ls2(blk.mlp(blk.norm2(t)))
        blk = self.blocks[self.last]
        C = t.shape[-1]
        a = blk.attn.qkv
        return F.linear(blk.norm1(t), a.weight[self.j * C:(self.j + 1) * C], None if a.bias is None else a.bias[self.j * C:(self.j + 1) * C])


def export_explicit(dino, path, n_cells=14, B=2):
    """ONNX (opset 17, dynamic B and N) of blocks 1..last through the explicit-attention graph; the patch embedding stays in PyTorch (as nadirx.trt).
    n_cells: side of the dummy canvas in cells. -> path"""
    from nadirx.trt import export
    f = dino.facets[0]
    m = ExplicitBlocks(dino.tnet, int(f[1:]) - 1, f[0]).float().eval()
    with torch.no_grad():
        t = dino.tnet.float().prepare_tokens_with_masks(torch.randn(B, 3, n_cells * dino.cell, n_cells * dino.cell))
    return export(m, (t,), path, ["tokens"], ["facet"], {"tokens": {0: "B", 1: "N"}, "facet": {0: "B", 1: "N"}}), m


def _engine_facet(dino, x, engine_fn):
    """Dino._trt with an arbitrary engine_fn(tokens (B, N, C)) -> (B, N, C): -> (B, C, h, w) float32."""
    vit = dino.tnet
    with torch.autocast("cuda", enabled=x.device.type == "cuda"):
        t = vit.prepare_tokens_with_masks(x)
    v = engine_fn(t)
    skip = 1 + getattr(vit, "num_register_tokens", 0)
    h, w = x.shape[2] // dino.cell, x.shape[3] // dino.cell
    return v[:, skip:].float().transpose(1, 2).reshape(len(x), -1, h, w)


@torch.no_grad()
def gate(dino, engine_fn, canvases, min_cos=0.999, p1_min=0.99, valid=None, raise_on_fail=True):
    """Start-up fidelity gate for an engine of blocks 1..9 (tokens -> facet tokens). canvases: list of uint8 (B, 1 or 3, H, W) tensors (fixed ones, a few
    sizes). Per canvas: per-cell cosine of the engine's facet vs Dino.__call__'s (dense, fp32/autocast reference) over `valid` cells (all cells if None;
    valid: list of (B,1,H,W) masks). Returns the minimum over canvases of the mean per-cell cosine; gate.last holds mean / p1 / min. Raises GateError
    when the mean is below min_cos or the 1st percentile below p1_min (the digest: fused attention under fp16 collapsed ViT features to cosine ~0.06)."""
    f = dino.facets[0]
    means, p1s = [], []
    for i, c in enumerate(canvases):
        ref = dino(c)[f]
        got = _engine_facet(dino, dino.prep(c), engine_fn)
        cos = F.cosine_similarity(ref, got, dim=1)                     # (B, h, w)
        if valid is not None:
            m = F.max_pool2d(valid[i].float(), dino.cell)[:, 0] > 0
            cos = cos[m]
        cos = cos.flatten().float()
        means.append(float(cos.mean()))
        p1s.append(float(torch.quantile(cos, 0.01)) if cos.numel() < 16_000_000 else float(cos.min()))
    gate.last = dict(mean=means, p1=p1s, min=min(means))
    if raise_on_fail and (min(means) < min_cos or min(p1s) < p1_min):
        raise GateError(f"engine rejected: mean cosine {min(means):.4f} (need {min_cos}), p1 {min(p1s):.4f} (need {p1_min})")
    return min(means)


class DinoV2:
    """Wrapper around a Dino with the same __call__ contract. opts: ring (default 0) for the trim's needed-cell dilation."""

    def __init__(self, dino, impl="orig", **opts):
        if impl not in VERSIONS:
            raise ValueError(f"unknown impl {impl}; one of {list(VERSIONS)}")
        self.dino, self.impl, self.opts = dino, impl, opts
        self.engine_fn = opts.get("engine_fn")

    def __getattr__(self, k):
        return getattr(self.dino, k)

    @torch.no_grad()
    def __call__(self, x, valid=None, ring=0):
        """uint8 (B, 1 or 3, H, W) -> {facet: (B, C, h, w) float32}. impl "trim": `valid` (B, 1, H, W) given -> only cells with a real pixel within `ring`
        cells are computed (zeros elsewhere); on those cells the result equals the DENSE Dino.__call__ (attention still sees every token),
        unlike drop_blank which re-computes with the blank tokens removed. impl "trt_explicit": engine_fn(tokens) if given, else Dino's own path."""
        d = self.dino
        if self.impl == "orig":
            return d(x, valid, ring)
        if self.impl == "trt_explicit":
            if self.engine_fn is None:
                return d(x, valid, ring)
            return {d.facets[0]: _engine_facet(d, d.prep(x), self.engine_fn)}
        if len(d.facets) != 1 or d.facets[0][0] not in "qkv":
            return d(x, valid, ring)
        return self._trim(d.prep(x), valid, ring)

    def _trim(self, x, valid, ring):
        d = self.dino
        vit, f = d.tnet, d.facets[0]
        last, kind = int(f[1:]) - 1, "qkv".index(f[0])
        h, w = x.shape[2] // d.cell, x.shape[3] // d.cell
        with torch.autocast("cuda", enabled=x.device.type == "cuda"):
            t = vit.prepare_tokens_with_masks(x)
            B, n_all, C = t.shape
            s = n_all - h * w
            if valid is None:
                cells = None
            else:
                cov = F.max_pool2d(valid.float(), d.cell)
                if ring > 0:
                    cov = F.max_pool2d(cov, 2 * ring + 1, 1, ring)
                cells = (cov.flatten(1) > 0).any(0).nonzero()[:, 0]     # union over the batch: one index set, one host sync
            for blk in vit.blocks[:max(last - 1, 0)]:
                t = blk(t)
            if last >= 1:
                blk = vit.blocks[last - 1]
                at = blk.attn
                n1 = blk.norm1(t)
                W, b = at.qkv.weight, at.qkv.bias
                nh, hd = at.num_heads, C // at.num_heads
                rows = torch.arange(s, n_all, device=x.device) if cells is None else s + cells
                lin = lambda z, a, c: F.linear(z, W[a:c], None if b is None else b[a:c])
                q = lin(n1[:, rows], 0, C).reshape(B, len(rows), nh, hd).transpose(1, 2)
                k, v = lin(n1, C, 3 * C).reshape(B, n_all, 2, nh, hd).unbind(2)
                o = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2))
                u = t[:, rows] + blk.ls1(at.proj(o.transpose(1, 2).reshape(B, len(rows), C)))
                u = u + blk.ls2(blk.mlp(blk.norm2(u)))
            else:
                rows = torch.arange(s, n_all, device=x.device) if cells is None else s + cells
                u = t[:, rows]
            blk = vit.blocks[last]
            a = blk.attn.qkv
            y = F.linear(blk.norm1(u), a.weight[kind * C:(kind + 1) * C], None if a.bias is None else a.bias[kind * C:(kind + 1) * C])
        if cells is None:
            full = y.float()
        else:
            full = torch.zeros(B, h * w, C, device=x.device)
            full[:, cells] = y.float()
        return {f: full.transpose(1, 2).reshape(B, C, h, w)}
