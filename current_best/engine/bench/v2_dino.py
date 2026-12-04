"""Benchmark of the speed_v2 DINO versions (coarse/rankers/dino_v2.py).

  python bench/v2_dino.py [--tiny] [--json out.json] [--reps 20]
  rows(dev, reps=20, sizes="real" | "tiny") -> list of dicts: version, shape, ms (median), peak_mb, max_diff (vs orig, on the cells compared), same_answer.

Real: DINOv2-B (random weights; timing does not depend on them) facet v9, B = 8 canvases of 33 x 33 cells (462 px) and 40 x 40, autocast fp16 on the GPU
(fp16-stored weights as Dino does), dense and with a valid mask (photo-shaped, ~40 % of the canvas). Versions: orig, trim (dense and valid), explicit_eager
(the ONNX graph's attention written as matmul + softmax, in PyTorch: a proxy for what a TensorRT engine computes). Tiny (CPU): 5 blocks of ViT-S, B = 2.
"same_answer": same max-cosine-defined top-10 cells... here: per-cell cosine to orig >= 0.999 on the compared cells.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import timed  # noqa: E402
from coarse.rankers import dino_tokens as PL  # noqa: E402
from coarse.rankers import dino_v2 as V2  # noqa: E402

SIZES = {"real": dict(B=8, sides=(462, 560), arch="dinov2_vitb14", depth=12, facet="v9"),
         "tiny": dict(B=2, sides=(112,), arch="dinov2_vits14", depth=5, facet="v4")}


def make_net(cfg, dev):
    from torch.hub import load
    local = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    net = (load(str(local), cfg["arch"], source="local", pretrained=False) if local.is_dir()
           else load("facebookresearch/dinov2:main", cfg["arch"], trust_repo=True, pretrained=False, skip_validation=True))
    net.blocks = net.blocks[:cfg["depth"]]
    for b in net.blocks:
        for ls in (b.ls1, b.ls2):
            if hasattr(ls, "gamma"):
                ls.gamma.data = torch.rand_like(ls.gamma) + 0.5
    return net.to(dev).eval().requires_grad_(False)


def _mb(dev):
    return torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else float("nan")


def rows(dev, reps=20, sizes="real"):
    dev = torch.device(dev)
    cfg = SIZES[sizes]
    d = PL.Dino("", [cfg["facet"]], dev, net=make_net(cfg, dev), half=dev.type == "cuda")
    f = cfg["facet"]
    out = []
    for side in cfg["sides"]:
        g = torch.Generator().manual_seed(0)
        x = torch.randint(0, 255, (cfg["B"], 1, side, side), generator=g, dtype=torch.uint8).to(dev)
        v = torch.zeros(cfg["B"], 1, side, side, device=dev)
        v[:, :, int(.3 * side):int(.75 * side), int(.2 * side):int(.8 * side)] = 1
        cells = (F.max_pool2d(v, 14)[:, 0] > 0)
        shape = f"B{cfg['B']} {side // 14}x{side // 14}"
        ref = d(x)[f]
        explicit = ExplicitEager(d)
        cases = [("orig", lambda: d(x)[f], None), ("trim", lambda: V2.DinoV2(d, "trim")(x)[f], None),
                 ("trim_valid", lambda: V2.DinoV2(d, "trim")(x, v)[f], cells.any(0)),
                 ("explicit_eager", lambda: explicit(x)[f], None)]
        for name, fn, sel in cases:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            ms, _, o = timed(fn, reps, warm=2 if dev.type == "cuda" else 1)
            a, b = (ref, o) if sel is None else (ref[:, :, sel], o[:, :, sel])
            cos = F.cosine_similarity(a.float(), b.float(), dim=1)
            out.append(dict(version=name, shape=shape, ms=round(ms, 2), peak_mb=round(_mb(dev), 1), max_diff=float((a.float() - b.float()).abs().max()),
                            min_cos=float(cos.min()), same_answer=bool(cos.min() >= 0.999)))
    return out


class ExplicitEager:
    """Dino.__call__ with explicit attention (same contract), through V2.ExplicitBlocks."""

    def __init__(self, d):
        fct = d.facets[0]
        self.d, self.m = d, V2.ExplicitBlocks(d.tnet, int(fct[1:]) - 1, fct[0])

    @torch.no_grad()
    def __call__(self, x):
        d = self.d
        with torch.autocast("cuda", enabled=x.is_cuda):   # an eager engine_fn needs the same autocast as Dino (fp16 weights)
            return {d.facets[0]: V2._engine_facet(d, d.prep(x), self.m)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cpu" and not a.tiny:
        sys.exit("real sizes need a GPU; use --tiny on a CPU")
    rs = rows(dev, a.reps if dev.type == "cuda" else 2, "tiny" if a.tiny else "real")
    print(f"{'version':16s} {'shape':14s} {'ms':>9s} {'peak MB':>8s} {'max diff':>9s} {'min cos':>9s} same")
    for r in rs:
        print(f"{r['version']:16s} {r['shape']:14s} {r['ms']:9.2f} {r['peak_mb']:8.1f} {r['max_diff']:9.2e} {r['min_cos']:9.6f} {r['same_answer']}")
    if a.json:
        Path(a.json).write_text(json.dumps(rs, indent=1))


if __name__ == "__main__":
    main()
