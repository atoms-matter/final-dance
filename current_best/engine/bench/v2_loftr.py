"""Benchmark of the speed_v2 LoFTR versions (nadirx/loftr_v2.py).

  python -m bench.v2_loftr --json out.json          # a CUDA GPU, real Orin-size shapes (4800 tokens, 640 x 480 windows)
  python -m bench.v2_loftr --tiny                   # the CPU (kernels through the shim), tiny shapes, to check the code path only

rows(dev, reps, sizes) -> list of dicts: part, version, shape, ms (median, CUDA events + synchronize), peak_mb, max_diff (vs the original), same
(same answer: attention / layer within 1e-4 relative in fp32 and 2e-3 in fp16, model: identical coarse matches and mkpts1 within 0.05 px).
Parts: "attention" (one LinearAttention call), "layer" (one self + one cross encoder layer), "fine_match" (FineMatching), "model" (a whole reference
LoFTR forward from the vendored code with random weights; backbone included). fp16 rows run under autocast on a GPU. Inputs are random but the model rows
use a textured image and a noisy copy of it, with the position encoding strengthened so that random weights still give matches.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

# running as `python bench/v2_loftr.py` puts bench/ first on sys.path, where bench/profile.py would shadow the stdlib `profile` that torch imports
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from bench.common import timed  # noqa: E402
import cuda_ops.v2_loftr as V  # noqa: E402
import _ref_loftr  # noqa: E402
from _ref_loftr.loftr_module.linear_attention import LinearAttention  # noqa: E402
from _ref_loftr.loftr_module.transformer import LoFTREncoderLayer  # noqa: E402
from _ref_loftr.utils.fine_matching import FineMatching  # noqa: E402
from nadirx import loftr_v2  # noqa: E402


def _peak(dev, fn):
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
    out = fn()
    return out, (torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else float("nan"))


class _Holder:
    def __init__(self, layers):
        self.loftr_coarse = type("T", (), {"layers": layers})()
        self.loftr_fine = type("T", (), {"layers": []})()


def _row(part, version, shape, ms, mb, diff, same):
    return dict(part=part, version=version, shape=shape, ms=round(ms, 4), peak_mb=None if mb != mb else round(mb, 1), max_diff=diff, same=bool(same))


def rows(dev, reps=20, sizes="real"):
    dev = torch.device(dev)
    real = sizes == "real"
    L, H, D = (4800, 8, 32) if real else (96, 8, 32)
    out = []
    torch.manual_seed(0)
    # 1. attention
    ref = LinearAttention().to(dev)
    for dt in (torch.float32, torch.float16) if dev.type == "cuda" else (torch.float32,):
        q, k, v = (torch.randn(1, L, H, D, device=dev).to(dt) for _ in range(3))
        r = ref(q, k, v)
        ms0, _, _ = timed(lambda: ref(q, k, v), reps)
        out.append(_row("attention", "orig", f"{L}x{H}x{D} {dt}".replace("torch.", ""), ms0, _peak(dev, lambda: ref(q, k, v))[1], 0.0, True))
        att = LinearAttention().to(dev).eval()
        h = loftr_v2.install(_Holder([type("L", (), {"attention": att})()]), "fused_attn")
        ms, _, o = timed(lambda: att(q, k, v), reps)
        d = ((o.float() - r.float()).abs().max() / r.float().abs().max()).item()
        out.append(_row("attention", "fused_attn", f"{L}x{H}x{D} {dt}".replace("torch.", ""), ms, _peak(dev, lambda: att(q, k, v))[1], d, d < (1e-4 if dt == torch.float32 else 2e-3)))
        h.restore()
    # 2. encoder layers
    lays = [LoFTREncoderLayer(256, 8, "linear").to(dev).eval() for _ in range(1)]
    lay = lays[0]
    x, s = torch.randn(1, L, 256, device=dev), torch.randn(1, L, 256, device=dev)

    def two(lay_):
        return lay_(x, x), lay_(x, s)
    with torch.no_grad():
        for half in (False, True) if dev.type == "cuda" else (False,):
            ac = torch.autocast("cuda", dtype=torch.float16, enabled=half)
            with ac:
                r = two(lay)
                ms0, _, _ = timed(lambda: two(lay), reps)
                out.append(_row("layer", "orig", f"self+cross {L}x256" + (" fp16" if half else ""), ms0, _peak(dev, lambda: two(lay))[1], 0.0, True))
                for impl in ("fused_attn", "fused_layer"):
                    h = loftr_v2.install(_Holder([lay]), impl)
                    ms, _, o = timed(lambda: two(lay), reps)
                    d = max(((a.float() - b.float()).abs().max() / b.float().abs().max()).item() for a, b in zip(o, r))
                    out.append(_row("layer", impl, f"self+cross {L}x256" + (" fp16" if half else ""), ms, _peak(dev, lambda: two(lay))[1], d, d < (2e-3 if half else 1e-4)))
                    h.restore()
    # 3. fine matching
    M = 500 if real else 6
    f0, f1 = torch.randn(M, 25, 128, device=dev), torch.randn(M, 25, 128, device=dev)
    data = dict(hw0_i=(480, 640), hw0_f=(240, 320), mkpts0_c=torch.zeros(M, 2, device=dev), mkpts1_c=torch.zeros(M, 2, device=dev), mconf=torch.ones(M, device=dev),
                b_ids=torch.zeros(M, dtype=torch.long, device=dev))
    fm = FineMatching().to(dev).eval()
    with torch.no_grad():
        d0 = dict(data)
        fm(f0, f1, d0)
        ms0, _, _ = timed(lambda: fm(f0, f1, dict(data)), reps)
        out.append(_row("fine_match", "orig", f"M{M} 5x5x128", ms0, _peak(dev, lambda: fm(f0, f1, dict(data)))[1], 0.0, True))
        h = loftr_v2.Handle(fm, "fused_fine")
        h.patch(fm, loftr_v2._fine_forward(fm, h))
        d1 = dict(data)
        fm(f0, f1, d1)
        ms, _, _ = timed(lambda: fm(f0, f1, dict(data)), reps)
        dd = (d1["expec_f"] - d0["expec_f"]).abs().max().item()
        out.append(_row("fine_match", "fused_fine", f"M{M} 5x5x128", ms, _peak(dev, lambda: fm(f0, f1, dict(data)))[1], dd, dd < 1e-4))
        h.restore()
    # 4. whole model
    hh, ww = (480, 640) if real else (96, 128)
    m = _ref_loftr.LoFTR(_ref_loftr.default_cfg()).to(dev).eval()
    m.pos_encoding.pe.mul_(10.0)
    g = torch.Generator().manual_seed(1)
    a = torch.rand(1, 1, hh, ww, generator=g).to(dev)
    b = (a + 0.05 * torch.randn(1, 1, hh, ww, generator=g).to(dev))

    def go():
        d = dict(image0=a, image1=b)
        with torch.no_grad():
            m(d)
        return d
    d0 = go()
    n = len(d0["mkpts0_f"])
    ms0, _, _ = timed(go, max(3, reps // 4))
    shape = f"{hh}x{ww}, {n} matches"
    out.append(_row("model", "orig", shape, ms0, _peak(dev, go)[1], 0.0, True))
    for impl in ("fused_attn", "fused_layer", "fused_fine", "all"):
        h = loftr_v2.install(m, impl)
        d = go()
        ms, _, _ = timed(go, max(3, reps // 4))
        same = len(d["mkpts0_f"]) == n and torch.equal(d["mkpts0_c"], d0["mkpts0_c"]) and torch.equal(d["mkpts1_c"], d0["mkpts1_c"])
        dm = (d["mkpts1_f"] - d0["mkpts1_f"]).abs().max().item() if same else float("nan")
        out.append(_row("model", impl, shape, ms, _peak(dev, go)[1], dm, same and dm < 0.05))
        h.restore()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    with tempfile.TemporaryDirectory() as t:
        if dev.type == "cpu":
            V.use_cpu_shim(V.build_shim(t))
            assert a.tiny, "on the CPU only --tiny runs (the shim runs every GPU thread as a thread)"
        res = rows(dev, 1 if dev.type == "cpu" else a.reps, "tiny" if a.tiny else "real")
    print(f"{'part':11s} {'version':12s} {'shape':32s} {'ms':>9s} {'peak MB':>8s} {'max diff':>10s} same")
    for r in res:
        print(f"{r['part']:11s} {r['version']:12s} {r['shape']:32s} {r['ms']:9.3f} {str(r['peak_mb']):>8s} {r['max_diff']:10.2e} {'y' if r['same'] else 'N'}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
