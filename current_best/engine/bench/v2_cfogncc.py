"""Benchmark of the masked-NCC versions (coarse/rankers/cfog_ncc_v2.py).

  python bench/v2_cfogncc.py                      # real Orin-size shapes, needs a GPU (n = 5184 / 2592, query 128 / 256 px, ...)
  python bench/v2_cfogncc.py --tiny               # CPU code-path check at small sizes (pure-torch tiled, fp16 emulation)
  python bench/v2_cfogncc.py --json out.json [--reps 20] [--cases 5184x128,2592x128]

rows(dev, reps, sizes) -> list of dicts: version, shape, ms (median, CUDA events), peak_mb (GPU max allocated during the call, None on CPU), max_diff
(vs "full", inside the allow circle), same (top-20 peaks as "full"), plus the plan() estimate. Inputs: a smooth random map with roads and blocks, the
CFOG features (cfog_fused on a GPU), and a query cut from the map at a known place under a rotated, eroded footprint mask.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from bench.common import timed  # noqa: E402
from coarse.rankers import cfog as CF  # noqa: E402
from coarse.rankers import cfog_ncc_v2 as N2  # noqa: E402

REAL = [(5184, 60), (5184, 128), (5184, 250), (5184, 400), (2592, 64), (2592, 128), (1296, 64), (648, 64)]   # (n, query side) at 2 m, 4 m, 8 m, 16 m
TINY = [(300, 23), (420, 70)]


def smooth_map(n, seed=0):
    r = np.random.default_rng(seed)
    a = cv2.GaussianBlur(r.normal(size=(n, n)).astype(np.float32), (0, 0), 6)
    a = (a - a.min()) / (np.ptp(a) + 1e-9) * 120 + 40
    for _ in range(max(3, n // 40)):
        x0, y0, x1, y1 = r.integers(0, n, 4)
        cv2.line(a, (int(x0), int(y0)), (int(x1), int(y1)), float(r.integers(20, 230)), int(r.integers(1, 4)))
    for _ in range(max(3, n // 30)):
        x, y = r.integers(0, n - 12, 2)
        a[y:y + int(r.integers(4, 12)), x:x + int(r.integers(4, 12))] = float(r.integers(10, 250))
    return np.clip(a + r.normal(0, 3, a.shape), 0, 255).astype(np.uint8)


def make(dev, n, h, seed=0):
    img = smooth_map(n, seed)
    r = c = n // 2 - h // 2
    m = np.zeros((h, h), np.uint8)
    cv2.fillPoly(m, [cv2.boxPoints(((h / 2, h / 2), (h * 0.8, h * 0.8), 17.0)).astype(np.int32)], 1)
    mask = torch.from_numpy(cv2.erode(m, np.ones((5, 5), np.uint8)).astype(np.float32)).to(dev)
    g = torch.from_numpy(img).to(dev)
    if CF.cuda_ops.ops(dev) is not None:
        fm, sq = CF.cfog_fused(g, True)
        q = CF.cfog_fused(torch.from_numpy(img[r:r + h, c:c + h].copy()).to(dev))
    else:
        fm = CF.cfog(g)
        sq = torch.zeros(fm.shape[1:], device=dev)
        for k in range(len(fm)):
            sq += fm[k] ** 2
        q = CF.cfog(torch.from_numpy(img[r:r + h, c:c + h].copy()).to(dev))
    Ho = n - h + 1
    yy, xx = torch.meshgrid(torch.arange(Ho, device=dev), torch.arange(Ho, device=dev), indexing="ij")
    allow = (yy - Ho / 2) ** 2 + (xx - Ho / 2) ** 2 <= (Ho / 2) ** 2
    return fm, sq, q, mask, allow, (r, c)


def _peaks(ncc, allow):
    ix, iy, v = CF.peaks(ncc, allow, 5, 20)
    return ix.cpu(), iy.cpu(), v.cpu()


def _same(a, b, tol=2e-5):
    if torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]):
        return True
    return set(zip(a[0].tolist(), a[1].tolist())) == set(zip(b[0].tolist(), b[1].tolist())) and bool(((a[2] - b[2]).abs() < tol).all())


def versions(dev):
    gpu = torch.device(dev).type == "cuda"
    v = [("full", dict(impl="full")), ("tiled", dict(impl="tiled")), ("tiled_best", dict(impl="tiled", T="best")),
         ("tiled_mixed", dict(impl="tiled_mixed"))]
    if gpu:
        v.insert(1, ("full_fused", dict(impl="full", fused=True)))
        v.append(("tiled_graph", dict(impl="tiled_graph")))
    return v


def rows(dev, reps=20, sizes="real", cases=None):
    dev = torch.device(dev)
    out = []
    for n, h in cases or (TINY if sizes == "tiny" else REAL):
        fm, sq, q, mask, allow, planted = make(dev, n, h)
        Ho = n - h + 1
        ref = pk_ref = None
        plan = N2.plan(n, h, h)
        for name, kw in versions(dev):
            st = {}
            use_allow = allow if name != "full" and name != "full_fused" else None
            fn = lambda: N2.masked_ncc_v2(fm, sq, q, mask, Ho, Ho, allow=use_allow, stats=st if kw["impl"] != "full" else None, **kw)
            if dev.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            ms, _, res = timed(fn, reps=reps if dev.type == "cuda" else 1, warm=1)
            peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20 if dev.type == "cuda" else None
            pk = _peaks(res, allow)
            if name == "full":
                ref, pk_ref = res, pk
            d = (res[allow] - ref[allow]).abs().max().item()
            out.append(dict(version=name, n=n, query=h, shape=[n, n, h, h], ms=ms, peak_mb=peak, max_diff=d, same=_same(pk, pk_ref),
                            best_at_planted=(int(pk[1][0]), int(pk[0][0])) == planted, T=st.get("T"), tiles=st.get("tiles"), kept=st.get("kept"),
                            est_peak_mb=(st.get("est_peak_bytes") or 0) / 2 ** 20 or None, kernels=st.get("kernels"), graph=st.get("graph"),
                            half_fallbacks=st.get("half_fallbacks"), plan_bytes=plan["full" if name.startswith("full") else "tiled"]["bytes"]))
            del res
        del fm, sq, q, ref
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return out


def table(rs):
    hdr = f"{'version':12s} {'n':>5s} {'q':>4s} {'T':>5s} {'ms':>9s} {'peakMB':>8s} {'maxdiff':>9s} same planted"
    lines = [hdr]
    for r in rs:
        lines.append(f"{r['version']:12s} {r['n']:5d} {r['query']:4d} {str(r['T'] or ''):>5s} {r['ms']:9.1f} "
                     f"{(('%.0f' % r['peak_mb']) if r['peak_mb'] is not None else '-'):>8s} {r['max_diff']:9.1e} {'y' if r['same'] else 'N':>4s} "
                     f"{'y' if r['best_at_planted'] else 'n'}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cases", help="e.g. 5184x128,2592x64")
    a = ap.parse_args()
    if a.device == "cpu" and not a.tiny:
        sys.exit("real sizes need a GPU; use --tiny on the CPU")
    cs = [tuple(int(x) for x in c.split("x")) for c in a.cases.split(",")] if a.cases else None
    rs = rows(a.device, a.reps, "tiny" if a.tiny else "real", cs)
    print(table(rs))
    if a.json:
        Path(a.json).write_text(json.dumps(rs, indent=1))
