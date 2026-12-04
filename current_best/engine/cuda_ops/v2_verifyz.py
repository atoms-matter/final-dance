"""Launcher for cuda_ops/v2_verifyz.cu (the verify_z masked NCC). ops(dev) -> VOps, or None when the kernel can't be built there
(callers then use the torch version). use_cpu_shim(path) runs the same source on the CPU for tests (tests/check_verifyz_v2.py builds it)."""
import ctypes
import warnings
from pathlib import Path

import torch

from cuda_ops import _pack

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "v2_verifyz.cu"
SIGS = {"v2vz_ncc": "pppppp" + "p"}      # Fq, Fc, M, desc, shifts, out, cnt
NSHIFT, NCH, T = 25, 9, 256
_state = {"cuda": {}, "cuda_err": {}, "shim": None}


class VOps:
    def __init__(self, run, dev, backend):
        self.run, self.dev, self.backend = run, torch.device(dev), backend

    def ncc(self, Fq, Fc, M, desc, shifts, out, cnt, ncand):
        """Fq, Fc: packed (9, h, w) float32 blocks of ncand candidates; M: packed uint8 masks; desc int32 (ncand, 4) = h, w, float offset, byte offset;
        shifts int32 (25, 2) = dx, dy; out float32 (ncand, 25, 9); cnt int32 (ncand, 25). All contiguous on self.dev."""
        for t, dt in ((Fq, torch.float32), (Fc, torch.float32), (M, torch.uint8), (desc, torch.int32), (shifts, torch.int32),
                      (out, torch.float32), (cnt, torch.int32)):
            assert t.dtype == dt and t.is_contiguous() and t.device.type == self.dev.type, "v2vz_ncc: dtype / contiguity / device"
        assert desc.numel() == 4 * ncand and shifts.numel() == 2 * NSHIFT and out.numel() == ncand * NSHIFT * NCH and cnt.numel() == ncand * NSHIFT
        arr, keep = _pack(SIGS["v2vz_ncc"], (Fq, Fc, M, desc, shifts, out, cnt))
        self.run("v2vz_ncc", (NSHIFT * NCH, ncand, 1), (T, 1, 1), arr)
        del keep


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
            m = Module(SOURCE.read_text(), list(SIGS), torch.device("cuda", key), [], "v2_verifyz.cu")
            _state["cuda"][key] = VOps(m.launch, torch.device("cuda", key), f"NVRTC {m.arch}")
        except Exception as e:
            _state["cuda_err"][key] = e
            warnings.warn(f"v2_verifyz: kernel unavailable, using the torch version ({type(e).__name__}: {e})")
    return _state["cuda"].get(key)


def use_cpu_shim(path):
    if not path:
        _state["shim"] = None
        return
    L = ctypes.CDLL(str(path))
    L.v2vz_shim_run.argtypes = [ctypes.c_char_p] + [ctypes.c_uint] * 6 + [ctypes.POINTER(ctypes.c_void_p)]
    L.v2vz_shim_run.restype = ctypes.c_char_p

    def run(name, grid, block, arr):
        e = L.v2vz_shim_run(name.encode(), *grid, *block, arr)
        if e:
            raise RuntimeError(e.decode())

    _state["shim"] = VOps(run, "cpu", "CPU shim")
