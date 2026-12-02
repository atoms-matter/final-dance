"""Launcher for cuda_ops/v2_tokcorr.cu (fused robust re-rank of the token search). Same pattern as cuda_ops/__init__.py.

ops(dev) -> TokOps for that device, or None when the kernel can't be built (callers then keep the torch code).
use_cpu_shim(path) loads the CPU build (tests/check_tokcorr_v2.py builds it); ops("cpu") then runs the real kernel code on CPU tensors.
"""
import ctypes
import warnings
from pathlib import Path

import torch

from cuda_ops import _pack

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "v2_tokcorr.cu"
NMAXC = 2304            # largest n * n the kernel holds in shared memory (-DNMAXC)
THREADS = 256           # block size on a GPU (power of two <= MAXT = 512)
# argument kinds: p = tensor, i = int32, f = float32
SIGS = {"rerank_robust_kernel": "ppppppiiiiif", "rerank_robust_kernel_f16": "ppppppiiiiif"}
_state = {"cuda": {}, "cuda_err": {}, "shim": None}


class TokOps:
    def __init__(self, run, dev, threads, backend):
        self.run, self.dev, self.threads, self.backend = run, torch.device(dev), threads, backend

    def rerank_robust(self, P, m, M, ys, xs, pad, q):
        """P (C, n, n) float32, m (1, n, n) valid mask, M (C, H, W) float32 or float16 (map crop), ys / xs (K) score-map cells, pad = n - 1
        -> (K) float32: for each spot the mean of the better int(q * nvalid) per-token dot products, as windows_at + rerank_robust."""
        C, n = P.shape[0], P.shape[-1]
        H, W = M.shape[1:]
        assert P.shape == (C, n, n) and M.shape[0] == C and m.numel() == n * n, "shape mismatch"
        assert n * n <= NMAXC, f"photo side {n}: n * n must be <= {NMAXC}"
        assert P.dtype == torch.float32 and M.dtype in (torch.float32, torch.float16), "P float32; M float32 or float16"
        P, M = P.contiguous(), M.contiguous()
        m = m.to(torch.float32).contiguous()
        ys, xs = ys.to(torch.int32).contiguous(), xs.to(torch.int32).contiguous()
        for t in (P, m, M, ys, xs):
            assert t.device.type == self.dev.type, f"tensors must be on {self.dev}"
        K = ys.numel()
        out = torch.zeros(K, dtype=torch.float32, device=P.device)
        if K == 0:
            return out
        name = "rerank_robust_kernel" if M.dtype == torch.float32 else "rerank_robust_kernel_f16"
        arr, keep = _pack(SIGS[name], (P, m, M, ys, xs, out, C, n, H, W, pad, q))
        self.run(name, (K, 1, 1), (self.threads, 1, 1), arr)
        del keep
        return out


def ops(dev):
    """Kernel functions for `dev`, or None. CUDA: compiled once per device by NVRTC; a failure is reported once and remembered."""
    dev = torch.device(dev)
    if dev.type == "cpu":
        return _state["shim"]
    if dev.type != "cuda":
        return None
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _state["cuda"] and key not in _state["cuda_err"]:
        try:
            from cuda_ops.nvrtc import Module
            m = Module(SOURCE.read_text(), list(SIGS), torch.device("cuda", key), [f"NMAXC={NMAXC}", "MAXT=512"], "v2_tokcorr.cu")
            _state["cuda"][key] = TokOps(m.launch, torch.device("cuda", key), THREADS, f"NVRTC {m.arch}")
        except Exception as e:
            _state["cuda_err"][key] = e
            warnings.warn(f"v2_tokcorr: kernel unavailable, using torch ({type(e).__name__}: {e})")
    return _state["cuda"].get(key)


def error(dev="cuda"):
    dev = torch.device(dev)
    return _state["cuda_err"].get(dev.index if dev.index is not None else 0)


def use_cpu_shim(path, threads=64):
    """Tests: run the kernels on the CPU from the shared library at `path`; None turns it off."""
    if not path:
        _state["shim"] = None
        return
    L = ctypes.CDLL(str(path))
    L.shim_run.argtypes = [ctypes.c_char_p] + [ctypes.c_uint] * 6 + [ctypes.POINTER(ctypes.c_void_p)]
    L.shim_run.restype = ctypes.c_char_p

    def run(name, grid, block, arr):
        e = L.shim_run(name.encode(), *grid, *block, arr)
        if e:
            raise RuntimeError(e.decode())

    _state["shim"] = TokOps(run, "cpu", threads, "CPU shim")
