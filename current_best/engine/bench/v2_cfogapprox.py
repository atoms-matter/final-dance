"""Benchmark and synthetic cases for the result-changing CFOG versions (coarse/rankers/cfog_approx_v2.py).

  python bench/v2_cfogapprox.py --tiny                  # CPU code-path check, tiny sizes
  python bench/v2_cfogapprox.py --json out.json         # real Orin-size shapes (n ~ 5100 at 2 m, ~2600 at 4 m); needs a GPU

rows(dev, reps=20, sizes="real"|"tiny") -> one dict per (shape, version): ms (median, CUDA events), peak GPU MB, FFT calls, estimated bandwidth-model ms,
top-1 distance to the baseline (fine pixels, per ranker) and whether the top-1 agrees (within the NMS radius). A synthetic map is smooth noise plus random
rectangles and lines; the query is a rotated-footprint cut of it, so the true offset is known.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import timed  # noqa: E402
from coarse.rankers import cfog_approx_v2 as A  # noqa: E402
from coarse.rankers.cfog import cfog, structural  # noqa: E402

KINDS = ("normal", "repeat", "lowcontrast", "noisy")


def make_map(rng, n, kind="normal"):
    """Structured uint8 map n x n: smooth noise + random rectangles and lines. repeat: a 64 px motif tiled with small perturbations; lowcontrast: ~10 % contrast + noise."""
    def one(m):
        a = cv2.GaussianBlur(rng.standard_normal((m, m)).astype(np.float32), (0, 0), 10) * 90 + 128
        for _ in range(max(10, m * m // 9000)):
            x0, y0, w, h = rng.integers(0, m - 8), rng.integers(0, m - 8), rng.integers(6, 60), rng.integers(6, 60)
            a[y0:y0 + h, x0:x0 + w] = rng.uniform(20, 235)
        for _ in range(max(8, m * m // 15000)):
            cv2.line(a, tuple(int(v) for v in rng.integers(0, m, 2)), tuple(int(v) for v in rng.integers(0, m, 2)), float(rng.uniform(10, 245)), int(rng.integers(1, 4)))
        return a
    if kind == "repeat":
        tile = one(64)
        a = np.tile(tile, (n // 64 + 1, n // 64 + 1))[:n, :n]
        a = a + cv2.GaussianBlur(rng.standard_normal((n, n)).astype(np.float32), (0, 0), 6) * 12 + rng.standard_normal((n, n)).astype(np.float32) * 4
    else:
        a = one(n)
    if kind == "lowcontrast":
        a = (a - a.mean()) * 0.10 + 128 + rng.standard_normal((n, n)).astype(np.float32) * 2.5
    return np.clip(a, 0, 255).astype(np.uint8)


def make_case(seed, n=800, h=168, kind="normal", invert=False, noise=4.0):
    """One synthetic case. -> dict with fine (crop, canvas, mask) uint8/uint8/float32 arrays, coarse (same at half size), truth (i0, j0) in fine offsets, circle (ci, cj, R)."""
    rng = np.random.default_rng(seed)
    mp = make_map(rng, n, "normal" if kind == "noisy" else kind)
    noise = {"noisy": 40.0, "lowcontrast": 6.0}.get(kind, noise)
    R = 0.95 * (n - h) / 2
    ci = cj = (n - h) / 2 + rng.uniform(-4, 4)
    for _ in range(100):
        i0, j0 = int(rng.uniform(0, n - h)) // 2 * 2, int(rng.uniform(0, n - h)) // 2 * 2
        if math.hypot(i0 - ci, j0 - cj) <= 0.9 * R:
            break
    fp = np.zeros((h, h), np.uint8)
    box = cv2.boxPoints(((h / 2, h / 2), (h * 0.92, h * 0.78), float(rng.uniform(0, 180))))
    cv2.fillPoly(fp, [box.astype(np.int32)], 1)
    q = mp[i0:i0 + h, j0:j0 + h].astype(np.float32)
    q = cv2.GaussianBlur(q, (0, 0), 0.8) + rng.standard_normal(q.shape).astype(np.float32) * noise
    q = np.clip(255 - q if invert else q, 0, 255).astype(np.uint8) * fp
    er = lambda m: cv2.erode((m > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    mk_f = er(fp)
    mc = cv2.resize(mp, (n // 2, n // 2), interpolation=cv2.INTER_AREA)
    qc = cv2.resize(q, (h // 2, h // 2), interpolation=cv2.INTER_AREA)
    mk_c = er(cv2.resize(fp.astype(np.float32), (h // 2, h // 2), interpolation=cv2.INTER_AREA) > 0.5)
    return dict(fine=(mp, q, mk_f), coarse=(mc, qc, mk_c), truth=(i0, j0), circle=(ci, cj, R), n=n, h=h, kind=kind, invert=invert)


def _dev(case, dev):
    t = lambda tr: tuple(torch.from_numpy(a).to(dev) for a in tr)
    return t(case["fine"]), t(case["coarse"])


def _allow(case, dev, scale=1):
    ci, cj, R = case["circle"]
    n, h = case["n"], case["h"]
    N = (n - h) // scale + 1
    ii, jj = torch.meshgrid(torch.arange(N, device=dev), torch.arange(N, device=dev), indexing="ij")
    return torch.hypot(ii * scale - ci, jj * scale - cj) <= R


def run_case(impl, case, dev="cpu", K=32, r=6, nms_f=16, nms_c=8, struct_mode="tiles", method="fft", z_mode="pool", tensors=None):
    """One locate on a synthetic case (the same steps as locate_v2, without scene or files).
    -> {"cfog_fine" | "cfog_coarse" | "struct": (ij (m, 2) in FINE offsets, z)}; cfog_coarse offsets are multiplied by 2 so every list is comparable."""
    (fc, qf, mf), (cc, qc, mc) = tensors or _dev(case, dev)
    out = {}
    if impl in A.VERSIONS and impl.startswith("cascade"):
        res = A.cascade_core((fc, qf, mf), (cc, qc, mc), _allow(case, dev, 2), lambda i, j: torch.hypot(i.float() - case["circle"][0], j.float() - case["circle"][1]) <= case["circle"][2],
                             lambda ij: ij * 2, nms_c, nms_f, K=K, r=r, fine_struct=None if impl == "cascade_shared" else (fc, qf, mf),
                             struct_mode=struct_mode, method=method, z_mode=z_mode)
        res["cfog_coarse"] = (res["cfog_coarse"][0] * 2, res["cfog_coarse"][1])
        return res
    impl_cfog = impl
    for name, (m, q, mk), nms, sc in (("cfog_fine", (fc, qf, mf), nms_f, 1), ("cfog_coarse", (cc, qc, mc), nms_c, 2)):
        ij, _, z, _ = A.search_full(cfog(m), cfog(q), mk, _allow(case, dev, sc), nms, 20, impl_cfog)
        out[name] = (ij * sc, z)
    ij, _, z, _ = A.search_full(structural(fc), structural(qf), mf, _allow(case, dev, 1), nms_f, 20, "orig")
    out["struct"] = (ij, z)
    return out


def agreement(ref, got, truth, tol):
    """Top-1 distance (px), top-1 agree, top-5 recall of the baseline's top-5 spots, truth hit at 1 / 5, for one ranker's lists (m, 2)."""
    if not len(ref) or not len(got):
        return dict(d1=float("nan"), agree1=0.0, recall5=0.0, hit1=0.0, hit5=0.0)
    ref, got = ref.cpu(), got.cpu()
    t = torch.tensor(truth, dtype=torch.double)
    d1 = float(torch.hypot(*(ref[0].double() - got[0].double())))
    r5 = np.mean([bool((torch.hypot(*(got[:5].double() - r.double()).T) <= tol).any()) for r in ref[:5]])
    return dict(d1=d1, agree1=float(d1 <= tol), recall5=float(r5), hit1=float(torch.hypot(*(got[0].double() - t)) <= tol),
                hit5=float((torch.hypot(*(got[:5].double() - t).T) <= tol).any()))


# ------------------------------------------------------------------------------------------------------------------ bench rows

def rows(dev, reps=20, sizes="real"):
    dev = torch.device(dev)
    shapes = [(700, 112)] if sizes == "tiny" else [(5100, 400), (2600, 300)]
    out = []
    for n, h in shapes:
        h = h // 14 * 14
        case = make_case(1, n=n // 2 * 2, h=h // 2 * 2, kind="normal", invert=True)
        tens = _dev(case, dev)
        base = None
        for impl in A.VERSIONS:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            fn = lambda: run_case(impl, case, dev, tensors=tens)
            with A.count_ffts() as c:
                fn()
            ms, _, res = timed(fn, reps=reps if sizes != "tiny" else 2, warm=1)
            base = base or res
            row = dict(version=impl, kind=A.VERSIONS[impl][0], n_fine=n, canvas=h, ms=ms, ffts=c["n"], est_ms_fft_model=A.est_ms(impl, n, h),
                       peak_gpu_mb=(torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None))
            for rk in ("cfog_fine", "cfog_coarse", "struct"):
                a = agreement(base[rk][0], res[rk][0], case["truth"], 16)
                row[f"{rk}_top1_dist_px"], row[f"{rk}_top1_same"] = a["d1"], bool(a["agree1"])
            out.append(row)
        del tens
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() and not a.tiny else "cpu"
    rs = rows(dev, a.reps, "tiny" if a.tiny else "real")
    print(f"{'version':15s} {'n':>5s} {'ms':>9s} {'ffts':>5s} {'estFFTms':>9s} {'MB':>7s}  top1 dist px (fine, coarse, struct)  same")
    for r in rs:
        print(f"{r['version']:15s} {r['n_fine']:5d} {r['ms']:9.1f} {r['ffts']:5d} {r['est_ms_fft_model']:9.1f} {(r['peak_gpu_mb'] or 0):7.0f}  "
              f"{r['cfog_fine_top1_dist_px']:6.1f} {r['cfog_coarse_top1_dist_px']:6.1f} {r['struct_top1_dist_px']:6.1f}  "
              f"{int(r['cfog_fine_top1_same'])}{int(r['cfog_coarse_top1_same'])}{int(r['struct_top1_same'])}")
    if a.json:
        json.dump(rs, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
