"""Inspect an exported ONNX (nadirx/trt.py, tools/export_onnx.py) for fused attention ops and report how attention is written.

  python tools/v2/check_trt_export.py dino.onnx [--fail-on-fused]

TensorRT fp16 with a fused attention op (ScaledDotProductAttention / com.microsoft Attention / MultiHeadAttention / any custom-domain op with
'attention' in it) collapsed ViT features in published cases (docs/speed_v2/dino.md). Explicit attention = MatMul -> Softmax -> MatMul per block.
Also reports where the 1/sqrt(d) scale sits (a Mul/Div before the QK^T MatMul is the safe fp16 place) and the op histogram.
"""
import argparse
import collections
import sys


def inspect(path):
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(m)
    nodes = list(m.graph.node)
    ops = collections.Counter(n.op_type for n in nodes)
    fused = [n.name or n.op_type for n in nodes if "attention" in n.op_type.lower() or (n.domain not in ("", "ai.onnx") and "attention" in (n.name or "").lower())]
    prod = {o: n for n in nodes for o in n.output}
    softmaxes = [n for n in nodes if n.op_type == "Softmax"]
    pattern = 0
    scale_before = 0
    for sm in softmaxes:
        a = prod.get(sm.input[0])
        # scores may pass through Div/Mul (scale after QK^T) or Add (mask) before the Softmax
        while a is not None and a.op_type in ("Div", "Mul", "Add", "Cast"):
            a = prod.get(a.input[0])
        if a is not None and a.op_type == "MatMul":
            pattern += 1
            if any((prod.get(i) is not None and prod[i].op_type in ("Mul", "Div")) for i in a.input):
                scale_before += 1
    return dict(file=str(path), nodes=len(nodes), ops=dict(ops), fused_attention_ops=fused, softmax=len(softmaxes),
                explicit_matmul_softmax=pattern, scale_before_qk=scale_before)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--fail-on-fused", action="store_true")
    a = ap.parse_args()
    r = inspect(a.onnx)
    print(f"{r['file']}: {r['nodes']} nodes")
    print("  fused attention ops:", r["fused_attention_ops"] or "none")
    print(f"  Softmax {r['softmax']}, of which MatMul->Softmax (explicit attention): {r['explicit_matmul_softmax']}, scale applied to an operand before QK^T: {r['scale_before_qk']}")
    print("  ops:", ", ".join(f"{k}:{v}" for k, v in sorted(r["ops"].items())))
    if a.fail_on_fused and r["fused_attention_ops"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
