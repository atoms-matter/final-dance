"""Launcher for the tiled masked-NCC kernels (v2_cfogncc.cu), the same pattern as cuda_ops/__init__.py but self-contained.

ops(dev) -> Ops or None (the caller then runs its pure-torch version of the same math). On CUDA the kernels are compiled once per process
by NVRTC. use_cpu_shim(path) loads the CPU build (tests/check_cfogncc_v2.py builds it) so ops("cpu") runs the real kernel code on CPU tensors.
"""
import ctypes
import warnings
from pathlib import Path

import torch

SOURCE = Path(__file__).resolve().parent / "v2_cfogncc.cu"
# argument kinds: p tensor, i int32, f float32, l int64
SIGS = {"v2n_gather_f32": "ppppiiiii", "v2n_gather_f16": "ppppfiiiii", "v2n_prod": "ppppiii", "v2n_prod_var": "pppiii",
        "v2n_prod_h": "pppfiii", "v2n_finish": "pplplpfffiiiiiii"}
_state = {"cuda": {}, "cuda_err": {}, "shim": None}


def _pack(sig, args):
    assert len(sig) == len(args), "argument count"
    vals = []
    for k, v in zip(sig, args):
        if k == "p":
            assert isinstance(v, torch.Tensor), "expected a tensor"
            vals.append(ctypes.c_void_p(v.data_ptr()))
        elif k == "i":
            vals.append(ctypes.c_int(int(v)))
        elif k == "l":
            vals.append(ctypes.c_longlong(int(v)))
        else:
            vals.append(ctypes.c_float(float(v)))
    return (ctypes.c_void_p * len(vals))(*[ctypes.addressof(x) for x in vals]), vals


class Ops:
    def __init__(self, run, dev, ew, cap, backend):
        self.run, self.dev, self.ew, self.cap, self.backend = run, torch.device(dev), ew, cap, backend

    def _go(self, name, n, *args):
        for a in args:
            if isinstance(a, torch.Tensor):
                assert a.device.type == self.dev.type and a.is_contiguous(), f"{name}: tensors must be contiguous and on {self.dev}"
        arr, keep = _pack(SIGS[name], args)
        self.run(name, (max(1, min((n + self.ew - 1) // self.ew, self.cap)), 1, 1), (self.ew, 1, 1), arr)
        del keep

    @staticmethod
    def _need(t, dt, name):
        assert t.dtype == dt, f"{name}: expected {dt}, got {t.dtype}"

    def gather(self, out, fm, sq, org, T):
        """out (nb, C + 1, T, T) float32 <- tiles of fm (C, H, W) and sq (H, W) at org (nb, 2) int32 (device), zero beyond the map."""
        nb, C1 = out.shape[:2]
        C, H, W = fm.shape
        assert C1 == C + 1 and out.shape[2:] == (T, T) and sq.shape == (H, W) and org.dtype == torch.int32 and org.shape == (nb, 2)
        self._need(out, torch.float32, "out")
        self._need(fm, torch.float32, "fm")
        self._need(sq, torch.float32, "sq")
        self._go("v2n_gather_f32", out.numel(), out, fm, sq, org, H, W, T, C, nb)

    def gather_h(self, out, fm, mu, org, sm, T):
        """out (nb, C, T, T) float16 <- (tiles of fm - mu[c]) * sm."""
        nb, C = out.shape[:2]
        assert fm.shape[0] == C and mu.numel() == C and out.dtype == torch.float16 and org.shape == (nb, 2)
        self._go("v2n_gather_f16", out.numel(), out, fm, mu, org, sm, fm.shape[1], fm.shape[2], T, C, nb)

    def prod(self, out, Fm, Fq, Fk):
        """Fm (nb, C + 1, T, Tf) complex64, Fq (C, T, Tf), Fk (T, Tf) -> out (nb, C + 2, T, Tf) complex64."""
        nb, C1 = Fm.shape[:2]
        C, E = C1 - 1, Fk.numel()
        for t, n in ((out, "out"), (Fm, "Fm"), (Fq, "Fq"), (Fk, "Fk")):
            self._need(t, torch.complex64, n)
        assert out.numel() == nb * (C + 2) * E and Fq.numel() == C * E
        self._go("v2n_prod", nb * E, out, Fm, Fq, Fk, E, C, nb)

    def prod_var(self, out, Fm, Fk):
        """Fm (nb, C + 1, T, Tf) -> out (nb, C + 1, T, Tf): Fsq conj(Fk) then the channels' products."""
        nb, C1 = Fm.shape[:2]
        E = Fk.numel()
        assert out.numel() == Fm.numel() == nb * C1 * E
        self._go("v2n_prod_var", nb * E, out, Fm, Fk, E, C1 - 1, nb)

    def prod_h(self, out, Fm, Fq, g):
        """Fm (nb, C, T, Tf, 2) float16, Fq (C, T, Tf, 2) float16 -> out (nb, T, Tf, 2) float16 = g * sum_c Fm_c conj(Fq_c)."""
        nb, C = Fm.shape[:2]
        E = Fm.shape[2] * Fm.shape[3]
        for t in (out, Fm, Fq):
            assert t.dtype == torch.float16 and t.shape[-1] == 2
        assert out.numel() == nb * E * 2 and Fq.numel() == C * E * 2
        self._go("v2n_prod_h", nb * E, out, Fm, Fq, g, E, C, nb)

    def finish(self, out, num, num_batch_stride, vb, var_batch_stride, org, nscale, nf, qsum, C, T, Bh, Bw):
        """Writes the valid outputs of the tiles (see the .cu). num, vb: float32 tensors (strides in floats, per tile)."""
        nb = org.shape[0]
        Ho, Wo = out.shape
        self._need(out, torch.float32, "out")
        self._go("v2n_finish", nb * Bh * Bw, out, num, num_batch_stride, vb, var_batch_stride, org, nscale, nf, qsum, C, T, Bh, Bw, Ho, Wo, nb)


def ops(dev):
    """Kernels for `dev` or None. CUDA: compiled on the first call per device (a failure is warned about once and remembered)."""
    dev = torch.device(dev)
    if dev.type == "cpu":
        return _state["shim"]
    if dev.type != "cuda":
        return None
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _state["cuda"] and key not in _state["cuda_err"]:
        try:
            from cuda_ops.nvrtc import Module
            m = Module(SOURCE.read_text(), list(SIGS), torch.device("cuda", key), [], "v2_cfogncc.cu")
            _state["cuda"][key] = Ops(m.launch, torch.device("cuda", key), 256, 65535 * 8, f"NVRTC {m.arch}")
        except Exception as e:
            _state["cuda_err"][key] = e
            warnings.warn(f"v2_cfogncc: kernels unavailable, using the torch version ({type(e).__name__}: {e})")
    return _state["cuda"].get(key)


def use_cpu_shim(path):
    """Tests: run the kernels on the CPU from the library at `path`; None turns it off."""
    if not path:
        _state["shim"] = None
        return
    L = ctypes.CDLL(str(path))
    L.v2n_shim_run.argtypes = [ctypes.c_char_p] + [ctypes.c_uint] * 6 + [ctypes.POINTER(ctypes.c_void_p)]
    L.v2n_shim_run.restype = ctypes.c_char_p

    def run(name, grid, block, arr):
        e = L.v2n_shim_run(name.encode(), *grid, *block, arr)
        if e:
            raise RuntimeError(e.decode())

    _state["shim"] = Ops(run, "cpu", 32, 4, "CPU shim")
