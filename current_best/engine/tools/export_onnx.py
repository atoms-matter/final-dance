"""ONNX files of the four TensorRT parts (nadirx/trt.py), from the pipeline's own weights. Runs on any machine with the weights (CPU is fine);
the files go to <models>/onnx (or --out), where Pipeline.warm builds the board's plans from them.

  python tools/export_onnx.py --config CFG.json [--out DIR] [--parts dino desc minima_backbone minima_coarse]

Each part is also run in PyTorch on the same input and the output saved beside it (<part>.ref.pt), so tests/check_trt.py on the board can
compare the engine with the network it came from without loading the pipeline twice.
"""
import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "fine_bs" / "scripts", ROOT / "fine_bs"):
    sys.path.insert(0, str(p))
from nadirx import config as C  # noqa: E402
from nadirx import trt as TRT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--parts", nargs="+", default=list(TRT.PARTS), choices=TRT.PARTS)
    a = ap.parse_args()
    cfg = C.load(a.config)
    mdl = C.models(cfg)
    out = Path(a.out or Path(cfg["models"]) / "onnx")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    from coarse.rankers import dino_tokens as PL
    from coarse.rankers import descriptors as DS
    if {"dino", "desc"} & set(a.parts):
        ext = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], "cpu", lora=mdl["maplora"], half=False)
    if "dino" in a.parts:
        m = TRT.DinoBlocks(ext.tnet, int(PL.DEFAULTS["facet"][1:]) - 1, PL.DEFAULTS["facet"][0])
        x = torch.randn(2, 33 * 33 + 1, 768)
        TRT.export(m, (x,), out / "dino.onnx", ["tokens"], ["facet"], {"tokens": {0: "B", 1: "N"}, "facet": {0: "B", 1: "N"}})
        with torch.no_grad():
            torch.save(dict(x=x, y=m(x)), out / "dino.ref.pt")
        print("dino.onnx", flush=True)
    if "desc" in a.parts:
        from nadirx.coarse import Desc
        heads = DS.Heads(ext, mdl["heads_dir"], "cpu")
        desc = Desc(ext, heads, "cpu", mdl["boq_ckpt"], mdl["mega_ckpt"], photo_only=True, half=False)
        m = TRT.DescPhoto(desc)
        x = torch.randn(1, 3, DS.WIN, DS.WIN)
        TRT.export(m, (x,), out / "desc.onnx", ["image"], ["boq", "megaloc"])
        with torch.no_grad():
            torch.save(dict(x=x, y=m(x)), out / "desc.ref.pt")
        print("desc.onnx", flush=True)
    if {"minima_backbone", "minima_coarse"} & set(a.parts):
        os.environ["NADIR_MINIMA_CKPT"] = str(mdl["s250"])
        import match_minima as mm
        cwd = os.getcwd()
        try:
            match = mm.load_matcher(str(mdl["minima_repo"]), "loftr", 0.2)
        finally:
            os.chdir(cwd)
        model = match.__self__.model.float().cpu().eval()
        img = torch.rand(1, 1, 480, 640)
        with torch.no_grad():
            c, f = model.backbone(img)
        if "minima_backbone" in a.parts:
            TRT.export(model.backbone, (img,), out / "minima_backbone.onnx", ["image"], ["coarse", "fine"])
            torch.save(dict(x=img, y=(c, f)), out / "minima_backbone.ref.pt")
            print("minima_backbone.onnx", flush=True)
        if "minima_coarse" in a.parts:
            m = TRT.MinimaCoarse(model)
            c1 = torch.roll(c, 3, dims=3)
            TRT.export(m, (c, c1), out / "minima_coarse.onnx", ["c0", "c1"], ["a", "b"])
            with torch.no_grad():
                torch.save(dict(x=(c, c1), y=m(c, c1)), out / "minima_coarse.ref.pt")
            print("minima_coarse.onnx", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
