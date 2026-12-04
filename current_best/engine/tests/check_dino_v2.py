"""Checks of coarse/rankers/dino_v2.py on the CPU with a small real DINOv2 ViT (random weights, 5 blocks): prints "dino_v2 ok".
trim == Dino.__call__ (all cells; and on the needed cells with a valid mask), explicit-attention blocks == stock blocks, ONNX export + checker +
onnxruntime parity, check_trt_export, the gate (passes a good engine, rejects a collapsed one)."""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coarse.rankers import dino_tokens as PL  # noqa: E402
from coarse.rankers import dino_v2 as V2  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}  {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def tiny_dino(facet="v4", depth=5, seed=0):
    from torch.hub import load
    torch.manual_seed(seed)
    net = load(str(Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"), "dinov2_vits14", source="local", pretrained=False)
    net.blocks = net.blocks[:depth]
    for b in net.blocks:                      # the default LayerScale 1e-5 makes blocks near-identity: make them matter
        for ls in (b.ls1, b.ls2):
            if hasattr(ls, "gamma"):
                ls.gamma.data = torch.rand_like(ls.gamma) + 0.5
    net.pos_embed.data.normal_(0, 0.5)
    return PL.Dino("", [facet], "cpu", net=net.eval().requires_grad_(False), half=False)


def canvases(B=2, side=112, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 255, (B, 1, side, side), generator=g, dtype=torch.uint8)
    v = torch.zeros(B, 1, side, side)
    v[0, :, 14:70, 20:90] = 1
    v[-1, :, 40:100, 0:60] = 1
    return x, v


def main():
    d = tiny_dino()
    x, v = canvases()
    ref = d(x)["v4"]
    out = V2.DinoV2(d, "trim")(x)["v4"]
    e = (ref - out).abs().max().item()
    check("trim == orig (all cells)", e < 1e-5, f"max abs {e:.2e} (scale {ref.abs().max():.2f})")
    for ring in (0, 1):
        o = V2.DinoV2(d, "trim")(x, v, ring)["v4"]
        cov = torch.nn.functional.max_pool2d(v, 14)
        if ring:
            cov = torch.nn.functional.max_pool2d(cov, 3, 1, 1)
        m = (cov > 0).any(0, keepdim=True).expand_as(ref)       # the kept cells are the union over the batch
        e = ((ref - o).abs() * m).max().item()
        check(f"trim valid ring={ring}: equals dense on the cells kept (union over batch), zeros elsewhere", e < 1e-5 and float(o[~m].abs().max()) == 0.0, f"max abs {e:.2e}, cells kept {m[0, 0].float().mean():.2f}")
    for f in ("q4", "k4", "v2"):
        d2 = PL.Dino("", [f], "cpu", net=d.net, half=False)
        e = (d2(x)[f] - V2.DinoV2(d2, "trim")(x)[f]).abs().max().item()
        check(f"trim facet {f}", e < 1e-5, f"{e:.2e}")
    d1 = PL.Dino("", ["v1"], "cpu", net=d.net, half=False)       # last block index 0: no penultimate block
    check("trim facet v1 (block 0)", (d1(x)["v1"] - V2.DinoV2(d1, "trim")(x)["v1"]).abs().max().item() < 1e-5)
    # explicit attention == stock
    with torch.no_grad():
        t = d.tnet.prepare_tokens_with_masks(d.prep(x))
        a = V2.ExplicitBlocks(d.tnet, 3, "v")(t)
        b = (lambda u: [u := blk(u) for blk in d.tnet.blocks[:3]][-1])(t)
        blk = d.tnet.blocks[3]
        b = blk.attn.qkv(blk.norm1(b))[..., 2 * 384:]
    check("explicit-attention blocks == stock", (a - b).abs().max().item() < 1e-5, f"{(a - b).abs().max():.2e}")
    # ONNX
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dino_explicit.onnx"
        _, m = V2.export_explicit(d, p, n_cells=6)
        import onnx
        onnx.checker.check_model(onnx.load(str(p)))
        check("onnx.checker", True)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "v2"))
        import check_trt_export as CT
        r = CT.inspect(p)
        check("explicit graph: no fused attention, MatMul->Softmax per block", not r["fused_attention_ops"] and r["explicit_matmul_softmax"] == 3, str(r["explicit_matmul_softmax"]))
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            fn = lambda tk: torch.from_numpy(sess.run(None, {"tokens": tk.float().numpy()})[0])
            x2 = torch.randint(0, 255, (1, 1, 154, 112), dtype=torch.uint8)     # another size than the export's
            got = V2.DinoV2(d, "trt_explicit", engine_fn=fn)(x2)["v4"]
            e = (got - d(x2)["v4"]).abs().max().item()
            check("onnxruntime == torch (dynamic B, N)", e < 1e-4, f"{e:.2e}")
            c = V2.gate(d, fn, [x, x2])
            check("gate passes the ONNX engine", c > 0.9999, f"min cos {c:.6f}")
        except ImportError:
            print("skip onnxruntime (not installed)")
            fn = lambda tk: m(tk)
        bad = lambda tk: fn(tk) + 3 * torch.randn_like(fn(tk)) * fn(tk).std()
        try:
            V2.gate(d, bad, [x])
            check("gate rejects a collapsed engine", False)
        except V2.GateError as ex:
            check("gate rejects a collapsed engine", True, str(ex)[:60])
    if FAIL:
        sys.exit(f"FAILED: {FAIL}")
    print("dino_v2 ok")


if __name__ == "__main__":
    main()
