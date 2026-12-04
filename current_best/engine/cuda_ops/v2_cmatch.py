"""Launcher for cuda_ops/v2_cmatch.cu (LoFTR coarse matching v2: log-domain arg-max, no transposed copy, temperature inside the kernels).
ops(dev) -> CMOps, or None when the kernels can't be built there (callers then use fused_match v1 or the original). use_cpu_shim(path) runs the
same source on the CPU for tests (tests/check_cmatch_v2.py builds it)."""
import ctypes
import warnings
from pathlib import Path

import numpy as np
import torch

from cuda_ops import _pack

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "v2_cmatch.cu"
T = 256
SIGS = {"cm_row_stats_f16": "pifppp", "cm_row_stats_f32": "pifppp", "cm_col_part_f16": "piiifpp", "cm_col_part_f32": "piiifpp",
        "cm_col_merge": "ppiippp", "cm_row_arg_f16": "pifpppppp" + "p", "cm_row_arg_f32": "pifpppppp" + "p", "cm_col_arg_f16": "piiifppp",
        "cm_col_arg_f32": "piiifppp", "cm_finalize": "ppppiiifiiiiip"}
_state = {"cuda": {}, "cuda_err": {}, "shim": None}


def inv_temperature(temp):
    """1 / T as torch computes it for `half_tensor / T` (float32 reciprocal of the float32 scalar), so s = half(raw * invT) is torch's value."""
    return float(np.float32(1.0) / np.float32(temp))


class CMOps:
    def __init__(self, run, dev, backend, nchunk):
        self.run, self.dev, self.backend, self.nchunk = run, torch.device(dev), backend, nchunk

    def _go(self, name, grid, block, *args):
        for a in args:
            if isinstance(a, torch.Tensor):
                assert a.device.type == self.dev.type and a.is_contiguous(), f"{name}: tensors must be contiguous and on {self.dev}"
        arr, keep = _pack(SIGS[name], args)
        self.run(name, grid, block, arr)
        del keep

    def match(self, raw, inv_t, thr, border, h0, w0, h1, w1):
        """raw (L, S) = einsum of the scaled features (float16 under autocast, or float32), before / temperature.
        -> (valid uint8 (L,), arg int32 (L,), best float32 (L,)): row i matches column arg[i] with confidence best[i] where valid[i]."""
        assert raw.dim() == 2 and raw.dtype in (torch.float16, torch.float32)
        L, S = raw.shape
        assert L == h0 * w0 and S == h1 * w1
        sfx = "f16" if raw.dtype == torch.float16 else "f32"
        M = raw.view(torch.int16) if sfx == "f16" else raw          # same bytes; the kernel reads fp16 bits
        f32 = dict(device=raw.device, dtype=torch.float32)
        nch = max(1, min(self.nchunk, L))
        per = (L + nch - 1) // nch
        nch = (L + per - 1) // per
        rm, rs, rb = (torch.empty(L, **f32) for _ in range(3))
        cm, cs, cb = (torch.empty(S, **f32) for _ in range(3))
        pm, ps, pv = (torch.empty(nch * S, **f32) for _ in range(3))
        pi = torch.empty(nch * S, device=raw.device, dtype=torch.int32)
        best = torch.empty(L, **f32)
        arg = torch.empty(L, device=raw.device, dtype=torch.int32)
        valid = torch.empty(L, device=raw.device, dtype=torch.uint8)
        cols = ((S + T - 1) // T, nch, 1)
        self._go(f"cm_row_stats_{sfx}", (L, 1, 1), (T, 1, 1), M, S, inv_t, rm, rs, rb)
        self._go(f"cm_col_part_{sfx}", cols, (T, 1, 1), M, L, S, per, inv_t, pm, ps)
        self._go("cm_col_merge", ((S + T - 1) // T, 1, 1), (T, 1, 1), pm, ps, nch, S, cm, cs, cb)
        self._go(f"cm_row_arg_{sfx}", (L, 1, 1), (T, 1, 1), M, S, inv_t, rm, rs, cm, cs, cb, best, arg)
        self._go(f"cm_col_arg_{sfx}", cols, (T, 1, 1), M, L, S, per, inv_t, rb, pv, pi)
        self._go("cm_finalize", ((L + T - 1) // T, 1, 1), (T, 1, 1), best, arg, pv, pi, nch, L, S, float(thr), int(border), h0, w0, h1, w1, valid)
        return valid, arg, best


def ops(dev, nchunk=16):
    dev = torch.device(dev)
    if dev.type == "cpu":
        return _state["shim"]
    if dev.type != "cuda":
        return None
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _state["cuda"] and key not in _state["cuda_err"]:
        try:
            from cuda_ops.nvrtc import Module
            m = Module(SOURCE.read_text(), list(SIGS), torch.device("cuda", key), [], "v2_cmatch.cu")
            _state["cuda"][key] = CMOps(m.launch, torch.device("cuda", key), f"NVRTC {m.arch}", nchunk)
        except Exception as e:
            _state["cuda_err"][key] = e
            warnings.warn(f"v2_cmatch: kernels unavailable, using fused_match v1 ({type(e).__name__}: {e})")
    return _state["cuda"].get(key)


def use_cpu_shim(path, nchunk=4):
    if not path:
        _state["shim"] = None
        return
    L = ctypes.CDLL(str(path))
    L.v2cm_shim_run.argtypes = [ctypes.c_char_p] + [ctypes.c_uint] * 6 + [ctypes.POINTER(ctypes.c_void_p)]
    L.v2cm_shim_run.restype = ctypes.c_char_p

    def run(name, grid, block, arr):
        e = L.v2cm_shim_run(name.encode(), *grid, *block, arr)
        if e:
            raise RuntimeError(e.decode())

    _state["shim"] = CMOps(run, "cpu", "CPU shim", nchunk)
