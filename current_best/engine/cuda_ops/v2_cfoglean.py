"""Launcher for v2_cfoglean.cu (pattern of cuda_ops/v2_cfogncc.py). ops(dev) -> Ops or None; use_cpu_shim(path) for tests."""
import ctypes
import warnings
from pathlib import Path

import torch

SOURCE = Path(__file__).resolve().parent / "v2_cfoglean.cu"
SIGS = {"v2l_cmul_sum": "pppiii", "v2l_prod_w": "pppii", "v2l_sqsub": "ppfii"}   # p tensor, i int32, f float32
_state = {"cuda": {}, "cuda_err": {}, "shim": None}


def _pack(sig, args):
    assert len(sig) == len(args)
    vals = []
    for k, v in zip(sig, args):
        if k == "p":
            assert isinstance(v, torch.Tensor)
            vals.append(ctypes.c_void_p(v.data_ptr()))
        elif k == "i":
            vals.append(ctypes.c_int(int(v)))
        else:
            vals.append(ctypes.c_float(float(v)))
    return (ctypes.c_void_p * len(vals))(*[ctypes.addressof(x) for x in vals]), vals


class Ops:
    def __init__(self, run, dev, ew, cap, backend):
        self.run, self.dev, self.ew, self.cap, self.backend = run, torch.device(dev), ew, cap, backend

    def _go(self, name, n, *args):
        for a in args:
            if isinstance(a, torch.Tensor):
                assert a.device.type == self.dev.type and a.is_contiguous(), f"{name}: contiguous tensors on {self.dev}"
        arr, keep = _pack(SIGS[name], args)
        self.run(name, (max(1, min((n + self.ew - 1) // self.ew, self.cap)), 1, 1), (self.ew, 1, 1), arr)
        del keep

    def cmul_sum(self, out, F, Q, accumulate=False):
        """out (P,) complex64 (+)= sum_c F[c] conj(Q[c]); F, Q (C, P) complex64 (any trailing shape, flattened)."""
        C = F.shape[0]
        P = out.numel()
        assert F.dtype == Q.dtype == out.dtype == torch.complex64 and F.numel() == Q.numel() == C * P
        self._go("v2l_cmul_sum", P, out, F, Q, P, C, int(accumulate))

    def prod_w(self, out, F, W):
        """out[c] = F[c] conj(W)."""
        C = F.shape[0]
        P = W.numel()
        assert F.dtype == out.dtype == W.dtype == torch.complex64 and F.numel() == out.numel() == C * P
        self._go("v2l_prod_w", P, out, F, W, P, C)

    def sqsub(self, var, t, nf):
        """var (L,) float32 -= t[c] ** 2 / nf for c in order; t (C, L)."""
        C, L = t.shape[0], var.numel()
        assert var.dtype == t.dtype == torch.float32 and t.numel() == C * L
        self._go("v2l_sqsub", L, var, t, nf, L, C)


def ops(dev):
    dev = torch.device(dev)
    if dev.type == "cpu":
        return _state["shim"]
    if dev.type != "cuda":
        return None
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _state["cuda"] and key not in _state["cuda_err"]:
        try:
            from cuda_ops.nvrtc import Module
            m = Module(SOURCE.read_text(), list(SIGS), torch.device("cuda", key), [], "v2_cfoglean.cu")
            _state["cuda"][key] = Ops(m.launch, torch.device("cuda", key), 256, 65535 * 8, f"NVRTC {m.arch}")
        except Exception as e:
            _state["cuda_err"][key] = e
            warnings.warn(f"v2_cfoglean: kernels unavailable, using torch ({type(e).__name__}: {e})")
    return _state["cuda"].get(key)


def use_cpu_shim(path):
    if not path:
        _state["shim"] = None
        return
    L = ctypes.CDLL(str(path))
    L.v2l_shim_run.argtypes = [ctypes.c_char_p] + [ctypes.c_uint] * 6 + [ctypes.POINTER(ctypes.c_void_p)]
    L.v2l_shim_run.restype = ctypes.c_char_p

    def run(name, grid, block, arr):
        e = L.v2l_shim_run(name.encode(), *grid, *block, arr)
        if e:
            raise RuntimeError(e.decode())

    _state["shim"] = Ops(run, "cpu", 32, 4, "CPU shim")
