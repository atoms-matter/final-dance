"""Benchmark of verify_z versions (nadirx/verify_v2.py).

  python -m bench.v2_verifyz [--json out.json] [--reps 20] [--tiny]       (on the Orin / any CUDA GPU; --tiny = small shapes, CPU path check)

rows(dev, reps=20, sizes="real") -> list of dicts: version, shape, ms (median, CUDA events + synchronize on a GPU), peak GPU MB, max |dz| vs the
cpu baseline, same answer (|dz| <= 1e-3 and same NaN). Shapes: one call ("single") and the 8 candidates of a frame ("many8", one batched call for
torch / fused, 8 sequential cpu calls for the baseline).
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from nadirx import verify_v2 as V  # noqa: E402
from check_verifyz_v2 import scene, shifted  # noqa: E402


def _time(fn, dev, reps):
    fn()
    ts = []
    for _ in range(reps):
        if dev.type == "cuda":
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); a.record(); fn(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        else:
            t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


def rows(dev, reps=20, sizes="real"):
    dev = torch.device(dev)
    dims = (600, 800, 200, 250) if sizes == "real" else (240, 320, 80, 100)
    g, q, H0 = scene(1, *dims)
    placements = [shifted(H0, d, d // 2, 1 + 0.01 * k) for k, d in enumerate((0, 3, 25, 60, -60, 120, -120, 170))]
    out = []
    impls = ["cpu", "torch"] + (["fused"] if dev.type == "cuda" or sizes != "real" else [])
    base = {}
    for shape, Hs in (("single", placements[:1]), ("many8", placements)):
        zc = [V.verify_z_cpu(q, g, H) for H in Hs]
        for impl in impls:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            fn = (lambda: [V.verify_z_v2(q, g, H, impl, dev) for H in Hs]) if impl == "cpu" else (lambda: V.verify_z_many(q, [g] * len(Hs), Hs, impl, dev))
            ms = _time(fn, dev, reps)
            z = fn()
            dz = max([abs(a - b) for a, b in zip(z, zc) if np.isfinite(a) and np.isfinite(b)] + [0.0])
            same = all(np.isnan(a) == np.isnan(b) for a, b in zip(z, zc)) and dz <= 1e-3
            out.append(dict(version=impl, shape=f"{shape} q{dims[2]}x{dims[3]} crop{dims[0]}x{dims[1]}", ms=round(ms, 2),
                            peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if dev.type == "cuda" else None,
                            max_dz=dz, same_answer=bool(same)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json"); ap.add_argument("--reps", type=int, default=20); ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu" and not a.tiny:
        print("no GPU: running --tiny"); a.tiny = True
    r = rows(dev, 3 if a.tiny and dev.type == "cpu" else a.reps, "tiny" if a.tiny else "real")
    for x in r:
        print("  ".join(f"{k}={v}" for k, v in x.items()))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))
