"""Memory readings of the running pipeline, one JSON line each. Off unless MEM_PROBE is set to the output path (e.g. MEM_PROBE=/out/memory.jsonl).

Events (all from inside the Python process):
  after_warmup   once, after Pipeline.warm() and before frame 1 (frame 0)
  after_run      after every Pipeline.run() returns
  after_tokens   after token search      } only on frame 1 and every STAGE_EVERY-th frame (MEM_PROBE_EVERY, default 25)
  after_cfog     after CFOG / structural }
  after_fine     after fine matching     }

Each line: frame, event, t (unix s), ts (UTC ISO), key (photo file name, when known), then
  vm_rss_kb, rss_anon_kb, rss_file_kb, rss_shmem_kb   /proc/self/status (VmRSS = RssAnon + RssFile + RssShmem)
  gdal_cache_used, gdal_cache_max                    bytes, GDALGetCacheUsed64 / GDALGetCacheMax64 of the libgdal rasterio loaded
  gdal_lib                                           that library's path (as mapped in this process)
  cuda_allocated, cuda_reserved, cuda_max_allocated  bytes, torch.cuda memory_allocated / memory_reserved / max_memory_allocated
Fields that cannot be read on this machine are null (e.g. no /proc on macOS). A failed reading never stops the pipeline.
"""
import ctypes
import json
import os
import time

# MEM_PROBE / MEM_PROBE_EVERY are read when used, not at import: an arm's "env" is applied by run_local after this module is imported.
frame = 0          # set by the runner before each Pipeline.run (1-based); 0 = before the first frame
key = None
_gdal = None       # (lib, path) once found; False if not found
_fh = None


def _path():
    return os.environ.get("MEM_PROBE")


def enabled():
    return bool(_path())


def _status():
    out = dict(vm_rss_kb=None, rss_anon_kb=None, rss_file_kb=None, rss_shmem_kb=None)
    names = {"VmRSS": "vm_rss_kb", "RssAnon": "rss_anon_kb", "RssFile": "rss_file_kb", "RssShmem": "rss_shmem_kb"}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in names:
                    out[names[k]] = int(v.split()[0])
    except OSError:
        pass
    return out


def _find_gdal():
    """The libgdal already mapped into this process (the one rasterio loaded), so the cache read is rasterio's cache, not a second copy's."""
    global _gdal
    if _gdal is not None:
        return _gdal
    _gdal = False
    try:
        import rasterio  # noqa: F401  (loads its libgdal if the pipeline has not yet)
    except Exception:
        pass
    paths = []
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                p = line.split()[-1] if len(line.split()) >= 6 else ""
                if "libgdal" in os.path.basename(p) and p not in paths:
                    paths.append(p)
    except OSError:
        pass
    paths.sort(key=lambda p: "rasterio" not in p)        # prefer the copy shipped with rasterio when there are several
    for p in paths:
        try:
            lib = ctypes.CDLL(p)                         # dlopen of an already-loaded path returns the same library instance
            lib.GDALGetCacheUsed64.restype = ctypes.c_int64
            lib.GDALGetCacheMax64.restype = ctypes.c_int64
            _gdal = (lib, p)
            break
        except Exception:
            continue
    return _gdal


def _gdal_cache():
    g = _find_gdal()
    if not g:
        return dict(gdal_cache_used=None, gdal_cache_max=None, gdal_lib=None)
    lib, p = g
    try:
        return dict(gdal_cache_used=int(lib.GDALGetCacheUsed64()), gdal_cache_max=int(lib.GDALGetCacheMax64()), gdal_lib=p)
    except Exception:
        return dict(gdal_cache_used=None, gdal_cache_max=None, gdal_lib=p)


def _cuda():
    out = dict(cuda_allocated=None, cuda_reserved=None, cuda_max_allocated=None)
    try:
        import torch
        if torch.cuda.is_available():
            out.update(cuda_allocated=int(torch.cuda.memory_allocated()), cuda_reserved=int(torch.cuda.memory_reserved()),
                       cuda_max_allocated=int(torch.cuda.max_memory_allocated()))
    except Exception:
        pass
    return out


def sample(event, frame_no=None, **extra):
    """Write one reading. Never raises."""
    global _fh
    path = _path()
    if not path:
        return
    try:
        t = time.time()
        rec = dict(frame=frame if frame_no is None else frame_no, event=event, t=round(t, 3),
                   ts=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1000):03d}Z", key=key)
        rec.update(_status())
        rec.update(_gdal_cache())
        rec.update(_cuda())
        rec.update(extra)
        if _fh is None:
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            _fh = open(path, "a")
        _fh.write(json.dumps(rec) + "\n")
        _fh.flush()
    except Exception:
        pass


def stage(event):
    """A per-stage reading, only on frame 1 and every STAGE_EVERY-th frame."""
    every = int(os.environ.get("MEM_PROBE_EVERY", "25") or 25)
    if _path() and frame >= 1 and (frame == 1 or frame % every == 0):
        sample(event)
