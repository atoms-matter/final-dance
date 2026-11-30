"""Benchmark and parity check of the custom kernels (cuda_ops) against the original torch code, on an NVIDIA GPU.

  python tools/bench_kernels.py                                   # synthetic map texture at the 2 m crop size
  python tools/bench_kernels.py --map-copy CFOG_DIR/pan_2.npy     # a real 8-bit map copy written by Cfog.write
  python tools/bench_kernels.py --minima-repo ~/MINIMA            # also whole MINIMA windows, with and without the fused matcher
  python tools/bench_kernels.py --json bench.json                 # keep the numbers

For Orin-like numbers run it inside the emulation the pipeline uses (MPS percentage, taskset to 4 cores); on a real Orin run it as is,
after `sudo nvpmodel -q` shows the mode. Every row is the median of --reps runs after a warm-up, original torch code against the custom
kernels, with the speedup, the peak GPU memory of each path, how far their outputs differ and, where it applies, whether the answer is the
same (top-20 spots for CFOG / structural, the match set for coarse matching). That last column is the one that decides.

"diff" is the largest absolute difference, except on the end-to-end CFOG / structural rows: there it is the 99.9th percentile and the
largest is in the answer column. Over flat map areas the NCC's variance is a difference of two near-equal float32 sums (cfog.py says so
at map_fft), so both versions return rounding noise there, and a different noise; the spots that matter are well away from that.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cuda_ops  # noqa: E402
from coarse.rankers import cfog as CF  # noqa: E402

ROWS = []
CUDA = True         # False only for --cpu-shim, a code-path smoke test on a machine without a GPU (times there mean nothing)


def timed(fn, reps):
    """-> (median ms, peak extra GPU memory MB, last output)"""
    out = fn()
    if not CUDA:
        ts = []
        for _ in range(reps):
            a = time.perf_counter()
            out = fn()
            ts.append((time.perf_counter() - a) * 1000)
        return statistics.median(ts), 0.0, out
    torch.cuda.synchronize()
    del out
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        out = fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts), (torch.cuda.max_memory_allocated() - base) / 2 ** 20, out


def row(name, t0, t1, m0, m1, diff, same=""):
    ROWS.append(dict(step=name, orig_ms=round(t0, 2), kernel_ms=round(t1, 2), speedup=round(t0 / t1, 2), orig_mb=round(m0), kernel_mb=round(m1),
                     max_diff=float(f"{diff:.3g}"), same=same))
    print(f"{name:42s} {t0:9.2f} {t1:9.2f} {t0 / t1:7.2f}x {m0:8.0f} {m1:8.0f} {diff:10.2e}  {same}", flush=True)


def texture(n, seed=0):
    """uint8 n x n with edges at many scales (smooth relief, lines, speckle, a flat patch), like a map crop."""
    r = np.random.default_rng(seed)
    a = np.cumsum(np.cumsum(r.normal(size=(n, n)).astype(np.float32), 0), 1)
    a = cv2.GaussianBlur(a, (0, 0), 3) + 0.2 * a
    a = (a - a.min()) / (np.ptp(a) + 1e-9) * 200
    a[r.random((n, n)) < 0.01] = 255
    for k in range(0, n, 97):
        a[k:k + 2, :] = 40
        a[:, (k * 7) % n] = 230
    a[: n // 6, : n // 6] = 90
    return a.astype(np.uint8)


def map_and_photo(args, n, hq, wq):
    if args.map_copy:
        m = np.load(args.map_copy, mmap_mode="r")
        y0, x0 = max(0, (m.shape[0] - n) // 2), max(0, (m.shape[1] - n) // 2)
        crop = np.zeros((n, n), np.uint8)
        part = np.asarray(m[y0:y0 + n, x0:x0 + n])
        crop[:part.shape[0], :part.shape[1]] = part
    else:
        crop = texture(n)
    oy, ox = n // 3, n // 2
    canvas = crop[oy:oy + hq, ox:ox + wq].copy()
    yy, xx = np.mgrid[:hq, :wq]
    mask = ((((yy - hq / 2) / (hq / 2)) ** 2 + ((xx - wq / 2) / (wq / 2)) ** 2) <= 1.0).astype(np.float32)   # photo corners masked out
    canvas[mask == 0] = 0
    return crop, canvas, mask, (oy, ox)


def bench_cfog(args, dev):
    for gsd, n in (("fine 2 m", args.n), ("coarse 4 m", args.n // 2 + 64)):
        crop, canvas, mask, truth = map_and_photo(args, n, args.query[0], args.query[1])
        g, q, mk = (torch.from_numpy(a).to(dev) for a in (crop, canvas, mask))
        for name, feat, fused in (("cfog", CF.cfog, lambda x: CF.cfog_fused(x, True)), ("structural", CF.structural, lambda x: (CF.structural_fused(x), None))):
            if name == "structural" and gsd != "fine 2 m":
                continue            # structural runs at the fine scale only
            t0, m0, f0 = timed(lambda: feat(g), args.reps)
            t1, m1, f1 = timed(lambda: fused(g)[0], args.reps)
            row(f"{name} features {gsd} ({n}x{n})", t0, t1, m0, m1, (f0 - f1).abs().max().item())
            del f0, f1

            def orig():
                Fm, Fsq, s = CF.map_fft(feat(g))
                return CF.masked_ncc(Fm, Fsq, s, feat(q), mk, n, n)

            def kern():
                f, sq = fused(g)
                Fm, Fsq, s = CF.map_fft(f, sq)
                del f, sq
                return CF.masked_ncc_fused(Fm, Fsq, s, fused(q)[0], mk, n, n)

            t0, m0, a = timed(orig, max(2, args.reps // 2))
            t1, m1, b = timed(kern, max(2, args.reps // 2))
            allow, nms = torch.ones_like(a, dtype=torch.bool), max(1, int(CF.HIT_M / (2 if gsd.startswith("fine") else 4)))
            pa, pb = CF.peaks(a, allow, nms, CF.N_OUT), CF.peaks(b, allow, nms, CF.N_OUT)
            same = torch.equal(pa[0], pb[0]) and torch.equal(pa[1], pb[1])
            best = (int(pb[1][0]), int(pb[0][0]))
            d = (a.contiguous() - b).abs().flatten()
            p999 = d[torch.randint(len(d), (min(len(d), 1_000_000),), device=d.device)].float().quantile(0.999).item()
            row(f"{name} one scale end to end {gsd}", t0, t1, m0, m1, p999,
                f"top-20 {'same' if same else 'DIFFERENT'}, best {'at the truth' if best == truth else best}, largest diff {d.max().item():.1e}")
            del a, b
            torch.cuda.empty_cache()


class OrigCoarseMatching(torch.nn.Module):
    """MINIMA's CoarseMatching at inference (dual softmax, no masks), line for line, for machines without the MINIMA checkout."""

    def __init__(self, thr=0.2, border_rm=2, temperature=0.1):
        super().__init__()
        self.thr, self.border_rm, self.temperature, self.match_type = thr, border_rm, temperature, "dual_softmax"

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1] ** .5, [feat_c0, feat_c1])
        sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0, feat_c1) / self.temperature
        conf_matrix = F.softmax(sim_matrix, 1) * F.softmax(sim_matrix, 2)
        data.update({"conf_matrix": conf_matrix})
        (h0, w0), (h1, w1), b = data["hw0_c"], data["hw1_c"], self.border_rm
        mask = (conf_matrix > self.thr).view(-1, h0, w0, h1, w1)
        if b > 0:
            mask[:, :b] = False; mask[:, :, :b] = False; mask[:, :, :, :b] = False; mask[:, :, :, :, :b] = False   # noqa: E702
            mask[:, -b:] = False; mask[:, :, -b:] = False; mask[:, :, :, -b:] = False; mask[:, :, :, :, -b:] = False   # noqa: E702
        mask = mask.view(-1, h0 * w0, h1 * w1)
        mask = mask * (conf_matrix == conf_matrix.max(dim=2, keepdim=True)[0]) * (conf_matrix == conf_matrix.max(dim=1, keepdim=True)[0])
        mask_v, all_j_ids = mask.max(dim=2)
        b_ids, i_ids = torch.where(mask_v)
        j_ids = all_j_ids[b_ids, i_ids]
        mconf = conf_matrix[b_ids, i_ids, j_ids]
        scale = data["hw0_i"][0] / data["hw0_c"][0]
        data.update({"b_ids": b_ids, "i_ids": i_ids, "j_ids": j_ids, "mconf": mconf,
                     "mkpts0_c": torch.stack([i_ids % w0, i_ids // w0], dim=1) * scale,
                     "mkpts1_c": torch.stack([j_ids % w1, j_ids // w1], dim=1) * scale})


def coarse_matching_module(args):
    repo = Path(args.minima_repo or os.environ.get("MINIMA_REPO") or Path.home() / "MINIMA")
    if (repo / "third_party" / "LoFTR_minima").exists():
        for p in (str(repo / "third_party" / "LoFTR_minima"), str(repo)):
            if p not in sys.path:
                sys.path.insert(0, p)
        try:
            import kornia.utils.grid  # noqa: F401
        except ImportError:
            import kornia.geometry.grid as _g
            sys.modules["kornia.utils.grid"] = _g
        from third_party.LoFTR_minima.src.loftr.utils.coarse_matching import CoarseMatching
        cfg = dict(thr=0.2, border_rm=2, train_coarse_percent=0.2, train_pad_num_gt_min=200, match_type="dual_softmax", dsmax_temperature=0.1)
        return (lambda: CoarseMatching(cfg).eval()), "MINIMA CoarseMatching"
    return OrigCoarseMatching, "local copy of MINIMA CoarseMatching"


def bench_matching(args, dev):
    from nadirx.fused_match import install
    make, src = coarse_matching_module(args)
    (h, w), C = args.grid, 256                    # default 60 x 80: a 640 x 480 window at 1/8
    L = h * w
    for scale, label in ((1.0, "confident"), (0.8, "borderline")):
        r = torch.Generator(device="cpu").manual_seed(0)
        f0 = torch.randn(1, L, C, generator=r)
        f1 = torch.randn(1, L, C, generator=r)
        k = L // 3
        f1[0, torch.randperm(L, generator=r)[:k]] = f0[0, torch.randperm(L, generator=r)[:k]] + 0.3 * torch.randn(k, C, generator=r)
        f0, f1 = (f0 * scale).to(dev), (f1 * scale).to(dev)
        data = dict(bs=1, hw0_i=(8 * h, 8 * w), hw1_i=(8 * h, 8 * w), hw0_c=(h, w), hw1_c=(h, w))
        orig, fused = make(), install(make())

        def run(m):
            d = dict(data)
            with torch.autocast("cuda", dtype=torch.float16, enabled=CUDA):
                m(f0, f1, d)
            return d

        t0, m0, a = timed(lambda: run(orig), args.reps)
        t1, m1, b = timed(lambda: run(fused), args.reps)
        pa, pb = set(zip(a["i_ids"].tolist(), a["j_ids"].tolist())), set(zip(b["i_ids"].tolist(), b["j_ids"].tolist()))
        if pa != pb:
            d = float("nan")
        else:
            d = ((a["mconf"] - b["mconf"]).abs() / a["mconf"]).max().item() if len(pa) else 0.0
        row(f"coarse matching {L}x{L} fp16, {label}", t0, t1, m0, m1, d,
            f"{len(pa)} matches, {'same set' if pa == pb else f'{len(pa ^ pb)} DIFFER'} ({src})")


def bench_minima(args, dev):
    from nadirx.fine_speed import load_minima
    try:
        repo = args.minima_repo or os.environ.get("MINIMA_REPO") or str(Path.home() / "MINIMA")
        plain, me = load_minima(repo, query_cache=True)
        fused, _ = load_minima(repo, query_cache=True, fused_match=True)
    except (FileNotFoundError, ImportError) as e:
        print(f"MINIMA window: skipped ({e})")
        return
    paste = me.paste
    crop, _, _, _ = map_and_photo(args, 1200, 10, 10)
    tc = crop[300:780, 200:840].copy()
    q = crop[380:660, 330:690].copy()
    qc = paste(q, 480, 640, (640 - q.shape[1]) // 2, (480 - q.shape[0]) // 2, int(np.median(q)))
    t0, m0, a = timed(lambda: plain(qc, tc), args.reps)
    t1, m1, b = timed(lambda: fused(qc, tc), args.reps)
    same = a[0].shape == b[0].shape and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    diff = float(np.abs(a[2] - b[2]).max()) if same and len(a[2]) else float("nan")
    row("MINIMA window 640x480 (query cache on)", t0, t1, m0, m1, diff, f"{len(a[0])} vs {len(b[0])} matches, points {'identical' if same else 'DIFFER'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=5128, help="map crop side at the fine scale (5128 = 10 km + a photo at 2 m)")
    ap.add_argument("--query", type=int, nargs=2, default=(128, 112), help="photo canvas height and width in pixels at 2 m")
    ap.add_argument("--map-copy", default=None, help="a real 8-bit map copy (pan_<gsd>.npy from Cfog.write) instead of a synthetic texture")
    ap.add_argument("--minima-repo", default=None, help="MINIMA checkout (default $MINIMA_REPO or ~/MINIMA): real CoarseMatching and whole windows")
    ap.add_argument("--grid", type=int, nargs=2, default=(60, 80), help="coarse grid of the matching test (60 x 80 = a 640 x 480 window)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--skip", nargs="*", default=[], choices=["cfog", "matching", "minima"])
    ap.add_argument("--strict-fp32", action="store_true", help="turn off TF32 in cuDNN / cuBLAS, so the original convolutions run in full fp32 as "
                    "the kernels do (torch allows TF32 for convolutions by default on Ampere, the A100 and the Orin)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--cpu-shim", default=None, help=argparse.SUPPRESS)     # smoke test of this script without a GPU (tests/check_kernels.py build)
    args = ap.parse_args()
    global CUDA
    if args.cpu_shim:
        CUDA, dev = False, "cpu"
        cuda_ops.use_cpu_shim(args.cpu_shim, rt=64)
        p = type("P", (), dict(name="CPU shim (code paths only, times mean nothing)", multi_processor_count=0))
    else:
        assert torch.cuda.is_available(), "needs an NVIDIA GPU"
        dev = "cuda"
        p = torch.cuda.get_device_properties(0)
    print(f"{p.name}, {p.multi_processor_count} SMs visible, torch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"MPS {os.environ.get('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE', 'off')}")
    if args.strict_fp32:
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    print(f"TF32 in cuDNN convolutions: {torch.backends.cudnn.allow_tf32} (the kernels are full fp32; see --strict-fp32)")
    t = time.time()
    if cuda_ops.ops(dev) is None:
        sys.exit(f"custom kernels could not be built: {cuda_ops.error(dev)}")
    print(f"kernels ready in {time.time() - t:.1f} s via {cuda_ops.ops(dev).backend}\n")
    print(f"{'step':42s} {'orig ms':>9s} {'kern ms':>9s} {'speedup':>8s} {'orig MB':>8s} {'kern MB':>8s} {'diff':>10s}  answer")
    if "cfog" not in args.skip:
        bench_cfog(args, dev)
    if "matching" not in args.skip:
        bench_matching(args, dev)
    if "minima" not in args.skip:
        bench_minima(args, dev)
    if args.json:
        json.dump(dict(device=p.name, sms=p.multi_processor_count, mps=os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"), torch=torch.__version__,
                       args=vars(args), rows=ROWS), open(args.json, "w"), indent=1)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
