"""Benchmark of the speed_v2 token-correlation versions (coarse/rankers/tokcorr_v2.py, cuda_ops/v2_tokcorr.cu).

  python bench/v2_tokcorr.py [--tiny] [--json out.json] [--reps 20]
  rows(dev, reps=20, sizes="real" | "tiny") -> list of dicts: version, shape, ms (median, CUDA events + synchronize), prep_ms (cache build),
  peak_mb (GPU), max_diff (vs the baseline, relative to the largest baseline score), same_answer (same best peak and >= 95 % of the baseline top-200 peaks).

Real sizes: C = 128 channels, crop 1430 x 1430 tokens (~2.2 GB of cached spectra at fp32 / n = 47), 19 and 86 versions in groups of 8 and 16; re-rank: 200 spots,
photo 47 x 47. On a CPU only --tiny runs (the real shapes need a GPU with several GB). Inputs: smooth random unit tokens with a planted noisy copy of the photo.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import timed  # noqa: E402
import coarse.rankers.dino_tokens as DT  # noqa: E402
from coarse.rankers import tokcorr_v2 as TV  # noqa: E402

SIZES = {"real": dict(C=128, H=1430, W=1430, n=47, nv=(19, 86), groups=(8, 16), spots=200, tile=None),
         "tiny": dict(C=16, H=90, W=100, n=9, nv=(5,), groups=(2,), spots=20, tile=32)}


def make_inputs(C, H, W, n, nver, dev, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    M = torch.empty(C, H, W, device=dev)
    for c in range(0, C, 16):                      # smooth random channels, built in pieces to bound the transient memory
        x = torch.randn(min(16, C - c), H, W, generator=g).to(dev)
        M[c:c + 16] = F.avg_pool2d(x[None], 5, 1, 2)[0]
    M = F.normalize(M, dim=0)
    y0, x0 = H // 3, W // 2
    K0 = F.normalize(M[:, y0:y0 + n, x0:x0 + n] + 0.05 * torch.randn(C, n, n, generator=g).to(dev), dim=0)
    Ks = [K0] + [F.normalize(K0 + 0.03 * i * torch.randn(C, n, n, generator=g).to(dev), dim=0) for i in range(1, nver)]
    return M, Ks, (y0, x0)


def stats(S, allow=None, nms=3):
    allow = torch.ones_like(S, dtype=torch.bool) if allow is None else allow.to(S.device)
    ix, iy, v = DT.peaks(S, allow, nms, 200)
    return (int(ix[0]), int(iy[0])), set(zip(ix.tolist(), iy.tolist()))


def _mb(dev):
    return torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else float("nan")


def rows_A(dev, reps, cfg):
    out = []
    C, H, W, n = cfg["C"], cfg["H"], cfg["W"], cfg["n"]
    old_tile = DT.TILE
    if cfg["tile"]:
        DT.TILE = cfg["tile"]
    try:
        for nver in cfg["nv"]:
            M, Ks, _ = make_inputs(C, H, W, n, nver, dev)
            allow = TV.circle_allow(H, W, n, 0.4 * min(H, W))           # 5 km of a ~5.2-7 km crop is 0.36-0.48 of the side
            variants = [("bmm", None, False)] + [(i, None, False) for i in TV.VERSIONS if i != "bmm"] + [(i, allow, True) for i in ("bmm", "planar", "half")]
            ref_out = None
            for group in cfg["groups"]:
                for impl, al, skip in variants:
                    name = impl + ("+skip" if skip else "")
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(dev)
                    f = TV.MapFFTv2(M, impl=impl, group=group, allow_tiles=al)
                    prep_ms, _, _ = timed(lambda: (f._prepare(n - 1), None)[1], reps=max(1, reps // 4), warm=0)
                    ms, _, res = timed(lambda: f.many(Ks), reps=reps, warm=1)
                    if impl == "bmm" and not skip and (ref_out is None or group == cfg["groups"][0]):
                        ref_out = res
                    scale = max(r.abs().max().item() for r in ref_out)
                    m = al.to(dev) if skip else None                                 # skipped tiles hold zeros: compare allowed outputs only
                    d = max(((a - b)[m] if skip else (a - b)).abs().max().item() for a, b in zip(res, ref_out))
                    (p0, s0), (p1, s1) = stats(ref_out[0], m), stats(res[0], m)
                    same = p0 == p1 and len(s0 & s1) >= 0.95 * len(s0)
                    out.append(dict(version=name, group=group, shape=f"C{C} {H}x{W} n{n} v{nver}", tiles=f"{f.nt}/{f.ny * f.nx}", ms=round(ms, 3),
                                    prep_ms=round(prep_ms, 3), peak_mb=round(_mb(dev), 1), max_diff=d / scale, same_answer="y" if same else "n"))
                    del f
            del M, Ks
    finally:
        DT.TILE = old_tile
    return out


def rows_B(dev, reps, cfg):
    from cuda_ops import v2_tokcorr
    C, H, W, n, K = cfg["C"], cfg["H"], cfg["W"], cfg["n"], cfg["spots"]
    g = torch.Generator().manual_seed(1)
    M = F.normalize(torch.randn(C, H, W, generator=g).to(dev), dim=0)
    P = F.normalize(torch.randn(C, n, n, generator=g), dim=0).to(dev)
    m = (torch.rand(1, n, n, generator=g) > 0.35).float().to(dev)
    ys, xs = torch.randint(0, H + n - 1, (K,), generator=g).to(dev), torch.randint(0, W + n - 1, (K,), generator=g).to(dev)
    out, ref = [], None
    for name, impl, Mx in (("torch", "torch", M), ("fused", "fused", M), ("fused_fp16map", "fused", M.half())):
        if impl == "fused" and v2_tokcorr.ops(dev) is None:
            out.append(dict(version=name, shape=f"C{C} {H}x{W} n{n} K{K}", ms=None, note="kernel unavailable"))
            continue
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        ms, _, r = timed(lambda: TV.rerank_robust_v2(P, m, Mx, ys, xs, n - 1, 0.5, impl=impl), reps=reps, warm=1)
        if ref is None:
            ref = r
        d = (r - ref).abs().max().item() / ref.abs().max().item()
        same = bool(torch.equal(r.argsort(descending=True)[:10], ref.argsort(descending=True)[:10])) or d < 1e-5
        out.append(dict(version=name, shape=f"C{C} {H}x{W} n{n} K{K}", ms=round(ms, 3), peak_mb=round(_mb(dev), 1), max_diff=d, same_answer="y" if same else "n"))
    return out


def rows(dev, reps=20, sizes="real"):
    dev = torch.device(dev)
    cfg = SIZES[sizes]
    return rows_A(dev, reps, cfg) + rows_B(dev, reps, cfg)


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
    tmp = None
    if dev.type == "cpu":                          # build the CPU shim so the fused kernel runs through the same launcher
        import tempfile
        from cuda_ops import v2_tokcorr
        from tests import check_tokcorr_v2 as CK
        tmp = tempfile.TemporaryDirectory()
        v2_tokcorr.use_cpu_shim(CK.build(tmp.name), threads=64)
    rs = rows(dev, a.reps if dev.type == "cuda" else 2, "tiny" if a.tiny else "real")
    print(f"{'version':16s} {'grp':>3s} {'shape':26s} {'tiles':>7s} {'ms':>10s} {'prep_ms':>9s} {'peak MB':>8s} {'max diff':>9s} same")
    for r in rs:
        print(f"{r['version']:16s} {str(r.get('group', '')):>3s} {r['shape']:26s} {r.get('tiles', ''):>7s} {str(r['ms']):>10s} {str(r.get('prep_ms', '')):>9s} "
              f"{str(r.get('peak_mb', '')):>8s} {r.get('max_diff', float('nan')):9.2e} {r.get('same_answer', '')} {r.get('note', '')}")
    if a.json:
        Path(a.json).write_text(json.dumps(rs, indent=1))


if __name__ == "__main__":
    main()
