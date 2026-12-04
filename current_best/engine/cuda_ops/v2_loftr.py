"""Launcher for v2_loftr.cu (LoFTR linear attention, encoder-layer LayerNorm fusions, fine matching, unfold-gather); see nadirx/loftr_v2.py.

ops(dev) -> Ops, or None when the kernels can't be built there (callers then keep the original torch code). Same scheme as cuda_ops/__init__.py:
NVRTC on CUDA, use_cpu_shim(path) for the tests (v2_loftr_shim.cpp built by build_shim()).
"""
import ctypes
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import torch

from cuda_ops import _pack

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "v2_loftr.cu"
GPU_BLOCKS = dict(AT=256, LT=128, FT=256)           # threads per block on a GPU (the .cu defaults)
SHIM_BLOCKS = dict(AT=64, LT=32, FT=64)             # the CPU build, so a block (one real thread per GPU thread) starts quickly
# argument kinds: p tensor (pointer), i int32, f float32
SIGS = {"la_kv_f32": "ppiiiiiip", "la_kv_f16": "ppiiiiiip", "la_q_f32": "pipiiiiiifp", "la_q_f16": "pipiiiiiifp",
        "la_small_f32": "pppiiiiiiifp", "la_small_f16": "pppiiiiiiifp", "ln_cat_f32": "ppppifp", "ln_cat_f16": "ppppifp",
        "ln_add_f32": "ppppifp", "ln_add_f16": "ppppifp", "fine_match_f32": "ppiiifp", "unfold_gather_f32": "ppiiiiiiip",
        "unfold_gather_f16": "ppiiiiiiip"}
QPB = 64                    # queries per block of la_q
SMALL = 64                  # sequences up to this length use the single-kernel la_small
_state = {"cuda": {}, "cuda_err": {}, "shim": None}


def _sfx(t):
    assert t.dtype in (torch.float32, torch.float16), f"float32 or float16 expected, got {t.dtype}"
    return "f16" if t.dtype == torch.float16 else "f32"


class Ops:
    def __init__(self, run, dev, blocks, backend):
        self.run, self.dev, self.blocks, self.backend = run, torch.device(dev), dict(blocks), backend

    def _go(self, name, grid, block, *args):
        for a in args:
            if isinstance(a, torch.Tensor):
                assert a.device.type == self.dev.type, f"{name}: tensors must be on {self.dev}"
        arr, keep = _pack(SIGS[name], args)
        self.run(name, grid, block, arr)
        del keep

    @staticmethod
    def _tok(t, B, n, H, D, what):
        """Row stride (elements per token) of a (B, n, H, D) view whose head dim is contiguous."""
        assert t.shape == (B, n, H, D) and t.stride(3) == 1 and t.stride(2) == D and t.stride(0) == n * t.stride(1) and t.stride(1) >= H * D, \
            f"{what}: need a (B, n, H, D) view with contiguous heads, got shape {tuple(t.shape)} strides {t.stride()}"
        return t.stride(1)

    def attention(self, q, k, v, eps=1e-6, splits=None):
        """LinearAttention.forward (no masks): q (B, L, H, D), k and v (B, S, H, D), D in (16, 32), float32 or float16, tokens may have a row stride
        larger than H * D (slices of a fused projection). -> (B, L, H * D) contiguous, same dtype as q."""
        B, L, H, D = q.shape
        S = k.shape[1]
        assert D in (16, 32) and q.dtype == k.dtype == v.dtype, "D 16 or 32, one dtype"
        sfx = _sfx(q)
        ldq, ldk, ldv = self._tok(q, B, L, H, D, "q"), self._tok(k, B, S, H, D, "k"), self._tok(v, B, S, H, D, "v")
        AT = self.blocks["AT"]
        out = torch.empty(B, L, H * D, device=q.device, dtype=q.dtype)
        if L <= SMALL and S <= SMALL:
            self._go(f"la_small_{sfx}", (H, B, 1), (AT, 1, 1), q, k, v, ldq, ldk, ldv, L, S, H, D, eps, out)
            return out
        ns = int(splits) if splits else max(1, min(8, -(-32 // (B * H)), -(-S // 32)))
        part = torch.empty(B, H, ns, D * D + D, device=q.device, dtype=torch.float32)
        self._go(f"la_kv_{sfx}", (ns, H, B), (AT, 1, 1), k, v, ldk, ldv, S, H, D, ns, part)
        self._go(f"la_q_{sfx}", (-(-L // QPB), H, B), (AT, 1, 1), q, ldq, part, L, S, H, D, ns, QPB, eps, out)
        return out

    def ln_cat(self, x, msg, w, b, eps, half_out):
        """x (R, C) float32, msg (R, C) float32 or float16 -> (R, 2C): [x, LayerNorm(msg)] in float16 if half_out else float32."""
        R, C = x.shape
        assert x.dtype == torch.float32 and msg.shape == x.shape and x.is_contiguous() and msg.is_contiguous() and C <= 256
        assert (msg.dtype == torch.float16) == bool(half_out), "the half variant takes half messages and writes half"
        out = torch.empty(R, 2 * C, device=x.device, dtype=torch.float16 if half_out else torch.float32)
        self._go(f"ln_cat_{_sfx(msg)}", (R, 1, 1), (self.blocks["LT"], 1, 1), x, msg, w, b, C, eps, out)
        return out

    def ln_add(self, x, msg, w, b, eps):
        """x + LayerNorm(msg): x (R, C) float32, msg float32 or float16 -> float32."""
        R, C = x.shape
        assert x.dtype == torch.float32 and msg.shape == x.shape and x.is_contiguous() and msg.is_contiguous() and C <= 256
        out = torch.empty_like(x)
        self._go(f"ln_add_{_sfx(msg)}", (R, 1, 1), (self.blocks["LT"], 1, 1), x, msg, w, b, C, eps, out)
        return out

    def fine_match(self, f0, f1, W, temp):
        """f0, f1 (M, W * W, C) float32 -> (M, 3): expected x, y on the normalised grid and std_x + std_y of the softmax heat map."""
        M, WW, C = f0.shape
        assert f1.shape == f0.shape and f0.dtype == f1.dtype == torch.float32 and f0.is_contiguous() and f1.is_contiguous()
        assert WW == W * W and WW <= 64 and C % 8 == 0 and C <= 256 and W >= 2
        out = torch.empty(M, 3, device=f0.device, dtype=torch.float32)
        if M:
            self._go("fine_match_f32", (M, 1, 1), (self.blocks["FT"], 1, 1), f0, f1, WW, W, C, temp, out)
        return out

    def unfold_gather(self, feat, ids, out, W, stride, pad, Lw):
        """feat (C, Hf, Wf) one image, ids (n,) int32 window numbers, out (n, W * W, C) same dtype: F.unfold(...) then select, no unfolded map."""
        C, Hf, Wf = feat.shape
        n = ids.numel()
        assert feat.is_contiguous() and out.is_contiguous() and ids.dtype == torch.int32 and out.shape == (n, W * W, C) and out.dtype == feat.dtype
        if n:
            self._go(f"unfold_gather_{_sfx(feat)}", (n, 1, 1), (self.blocks["FT"], 1, 1), feat, ids, C, Hf, Wf, W, stride, pad, Lw, out)


def ops(dev):
    """Kernel functions for `dev` or None. CUDA: compiled on the first call per device (a failure is warned about once and remembered)."""
    dev = torch.device(dev)
    if dev.type == "cpu":
        return _state["shim"]
    if dev.type != "cuda":
        return None
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    if key not in _state["cuda"] and key not in _state["cuda_err"]:
        try:
            from cuda_ops.nvrtc import Module
            m = Module(SOURCE.read_text(), list(SIGS), torch.device("cuda", key), [f"{k}={v}" for k, v in GPU_BLOCKS.items()], "v2_loftr.cu")
            _state["cuda"][key] = Ops(m.launch, torch.device("cuda", key), GPU_BLOCKS, f"NVRTC {m.arch}")
        except Exception as e:
            _state["cuda_err"][key] = e
            warnings.warn(f"cuda_ops.v2_loftr: kernels unavailable, using the original torch code ({type(e).__name__}: {e})")
    return _state["cuda"].get(key)


def use_cpu_shim(path, blocks=None):
    """Tests: run the kernels on the CPU from the shared library at `path` (build_shim); None turns it off."""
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

    _state["shim"] = Ops(run, "cpu", blocks or SHIM_BLOCKS, "CPU shim")


def build_shim(tmp, blocks=None, extra=()):
    """Compile v2_loftr_shim.cpp for the CPU into `tmp` -> path of the shared library (clang++ / g++, no CUDA)."""
    cxx = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or "c++"
    blocks = blocks or SHIM_BLOCKS
    lib = Path(tmp) / "libv2_loftr_shim.so"
    cmd = [cxx, "-std=c++20", "-ffp-contract=off", f"-I{HERE}", "-O2", "-shared", "-fPIC"] + [f"-D{k}={v}" for k, v in blocks.items()] + list(extra)
    subprocess.run(cmd + [str(HERE / "v2_loftr_shim.cpp"), "-o", str(lib)], check=True)
    return lib
