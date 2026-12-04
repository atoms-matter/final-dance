"""Every speed_v2 benchmark in one run, at real (Orin-size) shapes, into one JSON. Needs an NVIDIA GPU for timings; --tiny runs the code paths on the CPU.

  python bench/v2_all.py --json out/v2_all.json                    # whole card
  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=5 taskset -c 0-3 python bench/v2_all.py --json out/v2_mps5.json   # Orin-like (see tools/param/speed_v2.sbatch)
  python bench/v2_all.py --tiny --json /tmp/v2_tiny.json            # CPU smoke of every package's bench code path
  python bench/v2_all.py --sizes tiny --json out/v2_gpu_parity.json # GPU: NVRTC kernels vs torch at small sizes (the GPU parity check)
  python bench/v2_all.py --only tokcorr,cfoglean --reps 10

Per package it imports bench/v2_<pkg>.py and calls rows(dev, reps, sizes) (each row: version, shape, ms median, peak MB, diff vs baseline, same
answer). A package that is missing or fails is recorded with its error and the run goes on. The header records what the numbers are worth:
GPU name, SMs reported by the driver, SMs actually used by a grid (smid probe: under MPS the active-thread percentage is rounded, so "5 %"
of an A100 may be 6 SMs, not the NX's 4), clocks, MPS setting, CPU affinity, torch / CUDA versions.
"""
import argparse
import importlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PACKAGES = ["tokcorr", "cfogncc", "cfoglean", "cfogapprox", "search", "dino", "loftr", "fine", "verifyz"]

SMID_SRC = r"""
extern "C" __global__ void smid_probe(unsigned* out, long long spin) {
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    long long t0 = clock64();
    while (clock64() - t0 < spin) {}                    // keep every block resident long enough that the grid spreads over all SMs it may use
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}
"""


def smid_probe(dev, blocks=1024):
    """-> number of distinct SMs a large grid ran on (the SMs this process may use), or an error string."""
    try:
        from cuda_ops.nvrtc import Module
        import ctypes
        m = Module(SMID_SRC, ["smid_probe"], torch.device(dev), (), "smid_probe.cu")
        out = torch.zeros(blocks, dtype=torch.int32, device=dev)
        vals = [ctypes.c_void_p(out.data_ptr()), ctypes.c_longlong(2_000_000)]
        arr = (ctypes.c_void_p * 2)(*[ctypes.addressof(v) for v in vals])
        m.launch("smid_probe", (blocks, 1, 1), (32, 1, 1), arr)
        torch.cuda.synchronize()
        return int(torch.unique(out).numel())
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"


def header(dev):
    h = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node(), python=sys.version.split()[0], torch=torch.__version__,
             mps_pct=os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    try:
        h["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    except AttributeError:
        h["cpu_affinity"] = os.cpu_count()
    if dev.startswith("cuda"):
        p = torch.cuda.get_device_properties(0)
        h.update(gpu=p.name, sm_reported=p.multi_processor_count, cc=f"{p.major}.{p.minor}", mem_gb=round(p.total_memory / 2 ** 30, 1),
                 cuda=torch.version.cuda, sm_used=smid_probe(dev))
        from nadirx.speed_v2 import kernel_status
        h["kernels"] = kernel_status(dev)       # "ok" or the NVRTC error per module: rows of a module that failed are its TORCH FALLBACK
        try:
            from bench.device import nvidia_smi
            h["nvidia_smi"] = nvidia_smi()
        except Exception as e:
            h["nvidia_smi"] = str(e)
        for f in ("/etc/nv_tegra_release",):
            if os.path.exists(f):
                h["tegra"] = open(f).read().strip()[:200]
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--tiny", action="store_true", help="CPU code-path smoke at tiny sizes")
    ap.add_argument("--sizes", choices=("real", "tiny"), default=None, help="tiny on a GPU = fast parity of the NVRTC kernels vs torch on the GPU")
    ap.add_argument("--only", default="", help="comma list of packages")
    ap.add_argument("--skip", default="")
    a = ap.parse_args()
    dev = "cpu" if a.tiny or not torch.cuda.is_available() else "cuda"
    sizes = a.sizes or ("tiny" if dev == "cpu" else "real")
    pk = [p for p in (a.only.split(",") if a.only else PACKAGES) if p and p not in a.skip.split(",")]
    out = dict(header=header(dev), packages={})
    print(json.dumps(out["header"], indent=1, default=str))
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    for p in pk:
        t0 = time.time()
        rec = dict(ok=False)
        try:
            mod = importlib.import_module(f"bench.v2_{p}")
            rows = mod.rows(dev, reps=a.reps if dev != "cpu" and sizes == "real" else 1, sizes=sizes)
            rec.update(ok=True, rows=rows)
        except ModuleNotFoundError as e:
            rec["error"] = f"missing: {e}"
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["trace"] = traceback.format_exc()[-3000:]
        rec["seconds"] = round(time.time() - t0, 1)
        out["packages"][p] = rec
        n = len(rec.get("rows") or [])
        print(f"== {p}: {'ok' if rec['ok'] else 'FAILED'} ({n} rows, {rec['seconds']} s) {rec.get('error', '')}", flush=True)
        for r in (rec.get("rows") or [])[:60]:
            print("   ", {k: r[k] for k in list(r)[:8]})
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
        json.dump(out, open(a.json, "w"), indent=1, default=str)      # after every package, so a crash keeps what ran
    bad = [p for p, r in out["packages"].items() if not r["ok"]]
    kb = {m: s for m, s in (out["header"].get("kernels") or {}).items() if s != "ok"}
    if kb:
        print("KERNEL BUILD FAILED (these rows are torch fallbacks):", kb)
    print(f"v2_all done: {len(pk) - len(bad)}/{len(pk)} packages ok" + (f"; failed: {bad}" if bad else "") + f" -> {a.json}")


if __name__ == "__main__":
    main()
