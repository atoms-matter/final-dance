"""The board test for nadirx/trt.py (needs TensorRT, i.e. a Jetson with JetPack; PARAM has none). For each part in ONNX_DIR: build the plan
(timed), run it on the input tools/export_onnx.py saved, compare with the saved PyTorch output, and time engine against PyTorch fp16 autocast.

  python tests/check_trt.py --onnx ONNX_DIR [--cache /tmp/nadirx_trt] [--opt-level 3] [--fp32-layers norm --fp32-parts dino]

With --fp32-layers norm the --fp32-parts are built and checked twice: plain fp16, then fp16 with the norm layers pinned to fp32.

Pass: cosine >= 0.999 per output row and max relative error under 2e-2 (fp16). Then turn on trt in the config and run the accuracy A/B.
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nadirx import trt as TRT  # noqa: E402


def wall(fn, reps=20):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--cache", default="/tmp/nadirx_trt")
    ap.add_argument("--opt-level", type=int, default=3)
    ap.add_argument("--fp32-layers", choices=["none", "norm"], default="none")
    ap.add_argument("--fp32-parts", nargs="+", default=["dino"])
    a = ap.parse_args()
    bad = 0
    runs = []
    for part in TRT.PARTS:
        runs.append((part, None))
        if a.fp32_layers != "none" and part in a.fp32_parts:
            runs.append((part, TRT.fp32_set(a.fp32_layers)))
    for part, ops in runs:
        label = part + (" [fp32 norm]" if ops else "")
        onnx, ref = Path(a.onnx) / f"{part}.onnx", Path(a.onnx) / f"{part}.ref.pt"
        if not onnx.exists() or not ref.exists():
            print(f"skip {part}: no {onnx.name} / {ref.name}")
            continue
        plan = TRT.plan_path(a.cache, part, TRT.fp32_tag(ops))
        t = time.time()
        if not plan.exists():
            TRT.build(onnx, plan, TRT.PROFILES.get(part), opt_level=a.opt_level, fp32_layers=ops)
        eng = TRT.Engine(plan)
        r = torch.load(ref)
        xs = r["x"] if isinstance(r["x"], (tuple, list)) else (r["x"],)
        ys = r["y"] if isinstance(r["y"], (tuple, list)) else (r["y"],)
        xs = [x.cuda() for x in xs]
        out = eng(*xs)
        for i, (y, o) in enumerate(zip(ys, out)):
            y, o = y.float().cuda().flatten(0, -2), o.float().flatten(0, -2)
            cos = float(F.cosine_similarity(y, o, dim=-1).min())
            rel = float((y - o).abs().max() / y.abs().max().clamp(min=1e-9))
            ok = cos >= 0.999 and rel < 2e-2
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {label} output {i}: min cosine {cos:.5f}, max rel err {rel:.2e}")
        t_eng = wall(lambda: eng(*xs))
        print(f"     {label}: build/load {time.time() - t:.0f} s, engine {t_eng:.1f} ms per call on {tuple(xs[0].shape)}")
    print(f"\n{bad} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
