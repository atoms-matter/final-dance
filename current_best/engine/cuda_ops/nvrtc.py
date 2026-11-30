"""Compile CUDA source at run time with NVRTC and launch its kernels through the CUDA driver API, with ctypes only.

NVRTC ships with torch's CUDA wheels (and with JetPack), so this needs no nvcc, no host C++ compiler and no ninja: the same code runs on a
Windows or Linux laptop, on PARAM and on the Jetson. The kernels run on torch's current stream, so they order correctly with torch ops.
"""
import ctypes
import os
import sys
from pathlib import Path

import torch

WIN = sys.platform == "win32"


def _try(names):
    errs = []
    for n in names:
        try:
            return ctypes.CDLL(str(n)), str(n)
        except OSError as e:
            errs.append(f"{n}: {e}")
    raise OSError("not found:\n  " + "\n  ".join(errs))


def nvrtc_library():
    """-> (CDLL, where it came from). Looks where torch's wheels, the nvidia-* pip packages, a CUDA toolkit and JetPack put it."""
    major = (torch.version.cuda or "12").split(".")[0]
    tdir = Path(torch.__file__).resolve().parent
    nv = tdir.parent / "nvidia"
    if WIN:
        cands = [f"nvrtc64_{major}0_0.dll"] + sorted((tdir / "lib").glob("nvrtc64_*.dll"))
        cands += [p for p in sorted(nv.rglob("nvrtc64_*.dll")) if "builtins" not in p.name] if nv.exists() else []
        if os.environ.get("CUDA_PATH"):
            cands += sorted((Path(os.environ["CUDA_PATH"]) / "bin").glob("nvrtc64_*.dll"))
    else:
        cands = [f"libnvrtc.so.{major}", "libnvrtc.so"]
        cands += [p for p in sorted(nv.rglob("libnvrtc.so*")) if "builtins" not in p.name] if nv.exists() else []
        cands += sorted((tdir / "lib").glob("libnvrtc*.so*"))
        for root in (os.environ.get("CUDA_HOME"), "/usr/local/cuda"):
            if root:
                cands += [p for p in sorted(Path(root).glob("lib64/libnvrtc.so*")) + sorted(Path(root).glob("targets/*/lib/libnvrtc.so*"))
                          if "builtins" not in p.name]
    return _try(cands)


def driver_library():
    return _try(["nvcuda.dll"] if WIN else ["libcuda.so.1", "libcuda.so"])


class Module:
    """One NVRTC program with several extern "C" kernels, loaded into torch's CUDA context for `dev`."""

    def __init__(self, source, names, dev="cuda", defines=(), name="kernels.cu"):
        dev = torch.device(dev)
        torch.cuda.init()
        torch.empty(1, device=dev)                      # makes torch's (primary) context current on this thread
        self.dev = dev
        self.cu, self.cu_path = driver_library()
        self.rtc, self.rtc_path = nvrtc_library()
        self._types()
        cc = torch.cuda.get_device_capability(dev)
        self.image, self.arch, self.log = self._compile(source, cc, list(defines), name)
        self.ctx = ctypes.c_void_p()
        self._ok(self.cu.cuCtxGetCurrent(ctypes.byref(self.ctx)))
        self.mod = ctypes.c_void_p()
        self._ok(self.cu.cuModuleLoadData(ctypes.byref(self.mod), self.image))
        self.fn = {}
        for n in names:
            f = ctypes.c_void_p()
            self._ok(self.cu.cuModuleGetFunction(ctypes.byref(f), self.mod, n.encode()))
            self.fn[n] = f

    def _types(self):
        cu, rtc, P, U, S = self.cu, self.rtc, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t
        cu.cuLaunchKernel.argtypes = [P, U, U, U, U, U, U, U, P, ctypes.POINTER(P), ctypes.POINTER(P)]
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(P), ctypes.c_char_p]
        cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(P), P, ctypes.c_char_p]
        cu.cuCtxGetCurrent.argtypes = [ctypes.POINTER(P)]
        cu.cuCtxSetCurrent.argtypes = [P]
        cu.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        rtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(P), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, P, P]
        rtc.nvrtcCompileProgram.argtypes = [P, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        rtc.nvrtcGetProgramLogSize.argtypes = [P, ctypes.POINTER(S)]
        rtc.nvrtcGetProgramLog.argtypes = [P, ctypes.c_char_p]
        rtc.nvrtcGetPTXSize.argtypes = [P, ctypes.POINTER(S)]
        rtc.nvrtcGetPTX.argtypes = [P, ctypes.c_char_p]
        rtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(P)]
        rtc.nvrtcGetErrorString.restype = ctypes.c_char_p
        for fn in ("nvrtcGetCUBINSize", "nvrtcGetCUBIN"):
            if hasattr(rtc, fn):
                getattr(rtc, fn).argtypes = [P, ctypes.POINTER(S) if fn.endswith("Size") else ctypes.c_char_p]

    def _ok(self, r):
        if r != 0:
            s = ctypes.c_char_p()
            self.cu.cuGetErrorString(r, ctypes.byref(s))
            raise RuntimeError(f"CUDA driver error {r}: {(s.value or b'?').decode()}")

    def _compile(self, source, cc, defines, name):
        """Native code for this GPU (sm_XY); if this NVRTC is older than the GPU, PTX for the newest arch it knows, which the driver
        compiles on load. -> (image, arch, compile log)"""
        rtc = self.rtc
        tries = [(f"sm_{cc[0]}{cc[1]}", True)] + [(f"compute_{a}", False) for a in (cc[0] * 10 + cc[1], 90, 89, 87, 86, 80, 75)
                                                     if a <= cc[0] * 10 + cc[1]]
        errs = []
        for arch, native in tries:
            prog = ctypes.c_void_p()
            r = rtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), name.encode(), 0, None, None)
            if r != 0:
                raise RuntimeError(f"nvrtcCreateProgram: {rtc.nvrtcGetErrorString(r).decode()}")
            opts = [f"--gpu-architecture={arch}", "--std=c++17", "-DGEOLOC_NVRTC"] + [f"-D{d}" for d in defines]
            arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
            r = rtc.nvrtcCompileProgram(prog, len(opts), arr)
            n = ctypes.c_size_t()
            rtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
            buf = ctypes.create_string_buffer(n.value)
            rtc.nvrtcGetProgramLog(prog, buf)
            log = buf.value.decode(errors="replace")
            if r != 0:
                rtc.nvrtcDestroyProgram(ctypes.byref(prog))
                errs.append(f"{arch}: {rtc.nvrtcGetErrorString(r).decode()}\n{log}")
                if "gpu-architecture" not in log and "arch" not in log.lower():
                    break                                           # a real compile error: no point trying other archs
                continue
            if native and hasattr(rtc, "nvrtcGetCUBIN"):
                rtc.nvrtcGetCUBINSize(prog, ctypes.byref(n))
                img = ctypes.create_string_buffer(n.value)
                rtc.nvrtcGetCUBIN(prog, img)
            else:
                rtc.nvrtcGetPTXSize(prog, ctypes.byref(n))
                img = ctypes.create_string_buffer(n.value)
                rtc.nvrtcGetPTX(prog, img)
            rtc.nvrtcDestroyProgram(ctypes.byref(prog))
            return img.raw, arch, log
        raise RuntimeError("NVRTC compile failed:\n" + "\n".join(errs))

    def launch(self, name, grid, block, args):
        """args: a ctypes array of pointers to the argument values, as cuLaunchKernel takes them. Runs on torch's current stream."""
        cur = ctypes.c_void_p()
        self.cu.cuCtxGetCurrent(ctypes.byref(cur))
        if not cur.value:                                   # a thread that has not touched CUDA yet
            self._ok(self.cu.cuCtxSetCurrent(self.ctx))
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream)
        self._ok(self.cu.cuLaunchKernel(self.fn[name], *grid, *block, 0, stream, args, None))
