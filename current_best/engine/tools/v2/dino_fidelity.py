"""Fidelity of the speed_v2 DINO versions against Dino.__call__ on REAL DINOv2-B + maplora, on the CPU (one process, batch 1).

  TORCH_HOME=<torch home> python tools/v2/dino_fidelity.py --lora <maplora_ckpt.pt> --images <dir of 16-bit PNGs> [--n 20] [--n-onnx 3] [--tmp DIR]

Canvases: real thermal photos rendered north-up like the token search (coarse/photo.py rectify). The metadata is NOT at hand for these photos, so the
camera is fixed: fx = fy = 400 px, centre (160, 128), yaw 0 / pitch 0 / roll 0, altitude 400 m, 1 m per canvas pixel, north azimuth 0 (so ~33 cells a
side); the 16-bit -> 8-bit stretch is the 1-99 percentile one of load_frame (no undistortion). Per version, per valid cell (>= 70 % real pixels), cosine
of the centred PCA-128 tokens (the checkpoint's PCA, dino_tokens.project) with the original's: mean, p1, p10, min. FLOPs per call from the digest's roofline.
"""
import argparse
import glob
import json
import resource
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coarse.photo import rectify  # noqa: E402
from coarse.rankers import dino_tokens as PL  # noqa: E402
from coarse.rankers import dino_v2 as V2  # noqa: E402

D = 768


def flops(N, M, last=8, impl="orig"):
    """FLOPs per image: N tokens (cls + cells), M cells needed (trim), blocks 0..last-1 full + block `last`'s qkv (orig) / v only (trim)."""
    blk = lambda n, q: 24 * D * D * n + 4 * D * n * q
    pe = 2 * 588 * D * (N - 1)
    if impl == "orig":
        return pe + last * blk(N, N) + 6 * D * D * N
    full = (last - 1) * blk(N, N)
    pen = 2 * D * 2 * D * N + (2 * D * D + 2 * D * D + 16 * D * D) * M + 4 * D * M * N
    return pe + full + pen + 2 * D * D * M


def render(path):
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    v = raw[raw > 0]
    lo, hi = np.percentile(v, (1, 99)) if v.size else (0.0, 1.0)
    img = np.clip((raw - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    cam = dict(cam_fx=400.0, cam_fy=400.0, cam_cx=160.0, cam_cy=128.0, yaw=0.0, pitch=0.0, roll=0.0)
    c, m = rectify(img, cam, 400.0, 1.0, 0.0, 14)
    return torch.from_numpy(c)[None, None], torch.from_numpy(m.astype(np.float32))[None, None]


def cell_cos(a, b, pca, valid):
    pa, pb = PL.project(a, pca), PL.project(b, pca)
    cos = (pa * pb).sum(1)                                            # (B, h, w)
    cells = F.avg_pool2d(valid, 14)[:, 0] >= PL.CELL_VALID
    return cos[cells]


def summ(cs):
    c = torch.cat(cs)
    return dict(mean=float(c.mean()), p1=float(torch.quantile(c, 0.01)), p10=float(torch.quantile(c, 0.10)), min=float(c.min()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--n-onnx", type=int, default=3)
    ap.add_argument("--tmp", default=None)
    ap.add_argument("--json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    files = sorted(glob.glob(str(Path(a.images) / "*.png")))
    files = files[::max(1, len(files) // a.n)][:a.n]
    d = PL.Dino(PL.DEFAULTS["hub"], [PL.DEFAULTS["facet"]], "cpu", lora=a.lora, half=False)
    f = d.facets[0]
    pca = d.fixed_pca
    cs = {"trim": [], "trim_valid(r=0)": [], "onnx_explicit": []}
    fl, N = {}, []
    tmp = tempfile.TemporaryDirectory(dir=a.tmp)
    sess = None
    for i, p in enumerate(files):
        x, v = render(p)
        ref = d(x)[f]
        h = ref.shape[-1]
        n = 1 + h * ref.shape[-2]
        cs["trim"].append(cell_cos(ref, V2.DinoV2(d, "trim")(x)[f], pca, v))
        ot = V2.DinoV2(d, "trim")(x, v, 0)[f]
        cs["trim_valid(r=0)"].append(cell_cos(ref, ot, pca, v))
        cov = (F.max_pool2d(v, 14) > 0).float().mean().item()
        N.append((n, cov))
        if i < a.n_onnx:
            if sess is None:
                import onnxruntime as ort
                path = Path(tmp.name) / "dino_explicit.onnx"
                V2.export_explicit(d, path, n_cells=h)
                sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            fn = lambda tk: torch.from_numpy(sess.run(None, {"tokens": tk.float().numpy()})[0])
            cs["onnx_explicit"].append(cell_cos(ref, V2.DinoV2(d, "trt_explicit", engine_fn=fn)(x)[f], pca, v))
        print(f"{i + 1}/{len(files)} {Path(p).name} canvas {tuple(x.shape[2:])} tokens {n} kept-cell share {cov:.2f} "
              f"RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == 'darwin' else 2 ** 20):.2f} GB", flush=True)
    n = int(np.mean([t for t, _ in N]))
    cov = float(np.mean([c for _, c in N]))
    M = int(cov * (n - 1))
    fl = dict(orig=flops(n, n - 1, impl="orig"), trim=flops(n, n - 1, impl="trim"), trim_valid=flops(n, M, impl="trim"))
    print(f"\nmean tokens {n} (cls + cells), needed-cell share {cov:.2f}; {len(files)} photos ({a.n_onnx} for ONNX)")
    print(f"{'version':18s} {'photos':>6s} {'cells':>7s} {'mean':>10s} {'p1':>10s} {'p10':>10s} {'min':>10s} {'GFLOP/img':>10s} {'vs orig':>8s}")
    res = {}
    for k, v in cs.items():
        if not v:
            continue
        s = summ(v)
        g = fl["trim_valid" if k.startswith("trim_valid") else "trim" if k == "trim" else "orig"] / 1e9
        if k == "onnx_explicit":
            g = fl["orig"] / 1e9
        res[k] = dict(s, photos=len(v), cells=int(sum(len(c) for c in v)), gflop=g)
        print(f"{k:18s} {len(v):6d} {res[k]['cells']:7d} {s['mean']:10.7f} {s['p1']:10.7f} {s['p10']:10.7f} {s['min']:10.7f} {g:10.1f} {g / (fl['orig'] / 1e9):8.3f}")
    print(f"{'orig':18s} {'':6s} {'':7s} {'(ref)':>10s} {'':10s} {'':10s} {'':10s} {fl['orig'] / 1e9:10.1f} {1.0:8.3f}")
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == 'darwin' else 2 ** 20):.2f} GB")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(results=res, flops=fl, mean_tokens=n, needed_share=cov), indent=1))


if __name__ == "__main__":
    main()
