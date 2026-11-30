"""Custom CUDA kernels: CFOG / structural features and the masked NCC (coarse/rankers/cfog.py), LoFTR coarse matching (nadirx/fused_match.py).

ops(device) -> the kernel functions for that device, or None when they can't be built there; callers then keep the original torch code.
On CUDA the kernels (geoloc_kernels.cu) are compiled once per process by NVRTC (cuda_ops/nvrtc.py), which comes with the torch wheel:
no nvcc, host compiler or ninja is needed, on Windows or Linux.

use_cpu_shim(path) loads the same source compiled for the CPU (tests/check_kernels.py builds it): ops("cpu") then runs the real kernel
code on CPU tensors through this same launcher, slowly, so the tests can compare it with the original torch code without a GPU.
"""
import ctypes
import warnings
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "geoloc_kernels.cu"
TW, TH, EW = 32, 16, 256            # tile of the feature kernels (as in the .cu) and threads per block of the element-wise ones
RT_GPU = 256                        # threads per matrix row of the coarse-matching kernels, passed to NVRTC as -DRT
# argument kinds of every kernel: p = tensor (pointer), i = int32, f = float32
SIGS = {"cfog_kernel": "piippip", "struct_kernel": "piipp", "cmul_conj_kernel": "pppii", "sub_sq_div_kernel": "ppfi",
        "ncc_finish_kernel": "pppfiii", "row_stats_f32": "pipp", "row_stats_f16": "pipp", "row_conf_max_f32": "pipppppp",
        "row_conf_max_f16": "pipppppp", "match_finalize_kernel": "pppifiiiiip"}
_state = {"cuda": {}, "cuda_err": {}, "shim": None}


def _pack(sig, args):
    """Arguments -> (array of pointers to them, the ctypes values to keep alive), the layout cuLaunchKernel expects."""
    assert len(sig) == len(args), "argument count"
    vals = []
    for k, v in zip(sig, args):
        if k == "p":
            assert isinstance(v, torch.Tensor), "expected a tensor"
            vals.append(ctypes.c_void_p(v.data_ptr()))
        elif k == "i":
            vals.append(ctypes.c_int(int(v)))
        else:
            vals.append(ctypes.c_float(float(v)))
    arr = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(x) for x in vals])
    return arr, vals


class Ops:
    """The kernel calls the rankers use, with grid sizes and argument checks. `run(name, grid, block, packed args)` is NVRTC or the shim."""

    def __init__(self, run, dev, rt, ew_cap, backend):
        self.run, self.dev, self.rt, self.ew_cap, self.backend = run, torch.device(dev), rt, ew_cap, backend

    def _go(self, name, grid, block, *args):
        for a in args:
            if isinstance(a, torch.Tensor):
                assert a.device.type == self.dev.type and a.is_contiguous(), f"{name}: tensors must be contiguous and on {self.dev}"
        arr, keep = _pack(SIGS[name], args)
        self.run(name, grid, block, arr)
        del keep

    def _ew(self, n):
        return (max(1, min((n + EW - 1) // EW, self.ew_cap)), 1, 1), (EW, 1, 1)

    @staticmethod
    def _need(t, dtype, name):
        assert t.dtype == dtype, f"{name}: expected {dtype}, got {t.dtype}"

    def cfog(self, g, out, sq, prm):
        """g (H, W) float32 -> out (9, H, W); sq (H, W) the sum of squares, or None. prm: cos[9], sin[9], gauss[9] float32 on the device."""
        H, W = g.shape
        for t, n in ((g, "g"), (out, "out"), (prm, "prm")):
            self._need(t, torch.float32, n)
        assert out.numel() == 9 * H * W and prm.numel() == 27 and (sq is None or sq.numel() == H * W)
        self._go("cfog_kernel", ((W + TW - 1) // TW, (H + TH - 1) // TH, 1), (TW, TH, 1), g, H, W, out, out if sq is None else sq,
                 int(sq is not None), prm)

    def structural(self, g, out, prm):
        """g (H, W) float32 -> out (8, H, W), before the per-channel scaling. prm: th[8], k[3], pi."""
        H, W = g.shape
        assert out.numel() == 8 * H * W and prm.numel() == 12
        self._go("struct_kernel", ((W + TW - 1) // TW, (H + TH - 1) // TH, 1), (TW, TH, 1), g, H, W, out, prm)

    def cmul_conj(self, out, a, b, accumulate=False):
        """out = a * conj(b), or out += a * conj(b) (complex64)."""
        for t, n in ((out, "out"), (a, "a"), (b, "b")):
            self._need(t, torch.complex64, n)
        assert a.numel() == out.numel() == b.numel()
        self._go("cmul_conj_kernel", *self._ew(out.numel()), out, a, b, out.numel(), int(accumulate))

    def sub_sq_div(self, var, t, n):
        """var -= t ** 2 / n (float32)."""
        assert var.numel() == t.numel() and var.dtype == t.dtype == torch.float32
        self._go("sub_sq_div_kernel", *self._ew(var.numel()), var, t, n, var.numel())

    def ncc_finish(self, out, num, var, qsum):
        """out (Ho, Wo) = num / sqrt(max(var, 1e-6) * qsum) over the top-left Ho x Wo of num and var (H, W)."""
        assert num.shape == var.shape and out.shape[0] <= num.shape[0] and out.shape[1] <= num.shape[1]
        self._go("ncc_finish_kernel", *self._ew(out.numel()), out, num, var, qsum, num.shape[1], out.shape[0], out.shape[1])

    def _mat(self, M):
        assert M.dim() == 2 and M.dtype in (torch.float16, torch.float32), "a 2-D float16 or float32 matrix"
        return "f16" if M.dtype == torch.float16 else "f32"

    def row_stats(self, M, mx, sm):
        """Per row of M: max and sum of exp(x - max)."""
        assert mx.numel() == sm.numel() == M.shape[0]
        self._go(f"row_stats_{self._mat(M)}", (M.shape[0], 1, 1), (self.rt, 1, 1), M, M.shape[1], mx, sm)

    def row_conf_max(self, M, own_m, own_s, oth_m, oth_s, best, arg):
        """Per row r of M: max over j of exp(x - own_m[r]) / own_s[r] * exp(x - oth_m[j]) / oth_s[j], and the first j that reaches it."""
        assert own_m.numel() == best.numel() == arg.numel() == M.shape[0] and oth_m.numel() == M.shape[1] and arg.dtype == torch.int32
        self._go(f"row_conf_max_{self._mat(M)}", (M.shape[0], 1, 1), (self.rt, 1, 1), M, M.shape[1], own_m, own_s, oth_m, oth_s, best, arg)

    def match_finalize(self, rbest, rarg, cbest, valid, thr, border, h0, w0, h1, w1):
        assert rbest.numel() == h0 * w0 == valid.numel() and cbest.numel() == h1 * w1 and valid.dtype == torch.uint8
        self._go("match_finalize_kernel", *self._ew(rbest.numel()), rbest, rarg, cbest, rbest.numel(), thr, border, h0, w0, h1, w1, valid)


def ops(dev):
    """Kernel functions for `dev`, or None (then use the original torch code). CUDA: compiled on the first call per device; a failure is
    reported once and remembered."""
    dev = torch.device(dev)
    if dev.type == "cpu":
        return _state["shim"]
    if dev.type != "cuda":
        return None
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _state["cuda"] and key not in _state["cuda_err"]:
        try:
            from cuda_ops.nvrtc import Module
            m = Module(SOURCE.read_text(), list(SIGS), torch.device("cuda", key), [f"RT={RT_GPU}"], "geoloc_kernels.cu")
            _state["cuda"][key] = Ops(m.launch, torch.device("cuda", key), RT_GPU, 65535 * 16, f"NVRTC {m.arch} ({Path(m.rtc_path).name})")
        except Exception as e:      # no NVRTC, no driver, compile error: keep the original code and say why
            _state["cuda_err"][key] = e
            warnings.warn(f"cuda_ops: custom kernels unavailable, using the original torch code ({type(e).__name__}: {e})")
    return _state["cuda"].get(key)


def error(dev="cuda"):
    """Why ops(dev) is None, if it tried."""
    dev = torch.device(dev)
    return _state["cuda_err"].get(dev.index if dev.index is not None else 0)


def use_cpu_shim(path, rt=64):
    """Tests: run the kernels on the CPU from the shared library at `path` (built with -DRT=rt); None turns it off."""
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

    _state["shim"] = Ops(run, "cpu", rt, 4, "CPU shim")
