"""End-to-end locate() timings per section for the lean CFOG versions (coarse/rankers/cfog_lean_v2.py).

  python bench/v2_cfoglean.py --json out.json [--reps 5] [--impls orig,lean,lean_rank,lean_num,lean_stride] [--pow2]   # GPU, real sizes
  python bench/v2_cfoglean.py --tiny                                                                                   # CPU code path

Real sizes: a synthetic map copy written as pan_2.npy / pan_4.npy (6000 x 6000 at 2 m, 3000 x 3000 at 4 m; --map 6000), real PRIOR_M (5 km), photos at
100 / 200 / 300 m altitude (320 x 256 px camera model), so the 2 m crop is ~5100-5400 px. rows(dev, reps, sizes) -> list of dicts: impl, altitude,
total ms (median over reps, warm), sections (ms, from a separate profile=True pass: device-synchronised), first-call ms (plan creation, NVRTC), peak MB,
FFT sizes, whether the lists equal orig's (positions and order), max |dz|. Section times of the normal path are host wall time without syncs
(`ms_nosync`); a section that only enqueues kernels shows near zero there and its cost appears where the first sync happens: compare with the profile pass.
"""
import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from bench.v2_cfogncc import smooth_map  # noqa: E402
from coarse.rankers import cfog as CF  # noqa: E402
from coarse.rankers import cfog_lean_v2 as CL  # noqa: E402

IMPLS = list(CL.IMPLS)


class Scene:
    def north_az(self, lat, lon):
        return 3.0


def make_world(folder, map_px, alts, X0=512345.0, Y0=4012345.0, fx=800.0):
    """pan_2.npy (map_px) and pan_4.npy (map_px / 2) copies, one 16-bit photo (320 x 256), frames at the given altitudes (m)."""
    folder = Path(folder)
    for gsd, n in ((2.0, map_px), (4.0, map_px // 2)):
        np.save(folder / f"pan_{gsd:g}.npy", smooth_map(n, int(gsd)))
        json.dump(dict(x0=X0, y0=Y0, gsd=gsd), open(folder / f"pan_{gsd:g}.json", "w"))
    r = np.random.default_rng(3)
    ph = cv2.GaussianBlur(r.normal(size=(256, 320)).astype(np.float32), (0, 0), 3)
    cv2.imwrite(str(folder / "photo.png"), ((ph - ph.min()) / np.ptp(ph) * 40000 + 2000).astype(np.uint16))
    cam = dict(cam_fx=fx, cam_fy=fx, cam_cx=160.0, cam_cy=128.0, cam_k1=0.0, cam_k2=0.0, cam_p1=0.0, cam_p2=0.0, cam_k3=0.0, yaw=20.0, pitch=0.0, roll=0.0)
    frames = []
    for h in alts:
        gsd = h / fx          # ground metres per photo pixel at nadir
        frames.append(dict(path=str(folder / "photo.png"), cam=cam, key=f"alt{h}", h=float(h), lat=12.0, lon=77.0, gsd=gsd))
    return frames, (X0 + map_px, Y0 - map_px)


def rows(dev, reps=5, sizes="real", impls=None, alts=(100, 200, 300), map_px=6000, **opts):
    dev = "cuda" if str(dev).startswith("cuda") else str(dev)
    tiny = sizes == "tiny"
    out = []
    if tiny:
        CF.PRIOR_M, CF.HIT_M = 50.0, 10.0
        map_px, alts = 160, (50,)
    with tempfile.TemporaryDirectory() as t:
        frames, pxy = make_world(t, map_px, alts, fx=60.0 if tiny else 800.0)
        if tiny:
            cam = frames[0]["cam"]
            cam.update(cam_fx=60.0, cam_fy=60.0, cam_cx=32.0, cam_cy=24.0)
            r = np.random.default_rng(3)
            cv2.imwrite(str(Path(t) / "photo.png"), (cv2.GaussianBlur(r.normal(size=(48, 64)).astype(np.float32), (0, 0), 1.5) * 4000 + 20000).astype(np.uint16))
            frames[0]["gsd"] = 1.5
        scene = Scene()
        for f in frames:
            ref = None
            for impl in impls or IMPLS:
                L = CL.CfogLean(dev, fused=True, impl=impl, **opts)
                t0 = time.perf_counter()
                first = L.locate(f, scene, t, *pxy, {})
                if dev == "cuda":
                    torch.cuda.synchronize()
                first_ms = 1e3 * (time.perf_counter() - t0)
                ts, nosync = [], []
                for _ in range(reps if dev == "cuda" else 1):
                    t0 = time.perf_counter()
                    res = L.locate(f, scene, t, *pxy, {})
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    ts.append(1e3 * (time.perf_counter() - t0))
                    nosync.append(dict(L.timings))
                P = CL.CfogLean(dev, fused=True, impl=impl, profile=True, **opts)
                P.locate(f, scene, t, *pxy, {})
                P.timings = None
                P.locate(f, scene, t, *pxy, {})
                if ref is None:
                    ref = res
                same = all(res[k][0] == ref[k][0] for k in ref)
                dz = max(abs(res[k][1] - ref[k][1]) for k in ref)
                secs = {k: 1e3 * v for k, v in P.timings.items() if not k.startswith("_")}
                out.append(dict(impl=impl, altitude=f["h"], gsd=f["gsd"], total_ms=statistics.median(ts), first_call_ms=first_ms, sections_ms=secs,
                                ms_nosync={k: 1e3 * statistics.median(x.get(k, 0.0) for x in nosync) for k in nosync[0] if not k.startswith("_")},
                                peak_mb=P.timings.get("_peak_alloc_mb"), fft=[i["fft"][0] for i in P.info], channels=[i["channels"] for i in P.info],
                                crop_n=[i["n"] for i in P.info], same_lists=same, max_dz=dz, status=CL.VERSIONS[impl][0]))
                del L, P
                if dev == "cuda":
                    torch.cuda.empty_cache()
    return out


def table(rs):
    keys = ["canvas", "crop_read", "features", "rank_proj", "map_fft", "ncc", "allow", "peaks", "z", "empty_cache", "load_frame"]
    lines = [f"{'impl':12s} {'alt':>4s} {'total':>8s} {'first':>8s} " + " ".join(f"{k[:7]:>7s}" for k in keys) + "  peakMB  fft  same  dz"]
    for r in rs:
        s = r["sections_ms"]
        lines.append(f"{r['impl']:12s} {r['altitude']:4.0f} {r['total_ms']:8.0f} {r['first_call_ms']:8.0f} " + " ".join(f"{s.get(k, 0):7.0f}" for k in keys)
                     + f" {(r['peak_mb'] or 0):7.0f} {r['fft'][0]:5d} {'y' if r['same_lists'] else 'N'} {r['max_dz']:.1e}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--json")
    ap.add_argument("--impls")
    ap.add_argument("--map", type=int, default=6000)
    ap.add_argument("--pow2", action="store_true", help="also pass pow2_fft='23'")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.device == "cpu" and not a.tiny:
        sys.exit("real sizes need a GPU; use --tiny on the CPU")
    rs = rows(a.device, a.reps, "tiny" if a.tiny else "real", a.impls.split(",") if a.impls else None, map_px=a.map, **({"pow2_fft": "23"} if a.pow2 else {}))
    print(table(rs))
    if a.json:
        Path(a.json).write_text(json.dumps(rs, indent=1, default=str))
