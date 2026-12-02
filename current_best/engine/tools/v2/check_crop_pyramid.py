"""Crops through the pyramid vs the native path: pixel differences and seconds per crop, on the real map.

  NADIR_CROP_PYRAMID=<out folder of build_crop_pyramid.py> python tools/v2/check_crop_pyramid.py <fine root> <name> [--n 20] [--seed 0]

For random centres inside the map and the crop sizes / gsds the fine stage asks for at low and high altitude, prints per gsd: mean |diff|, p99 |diff|,
share of pixels differing by > 2 grey levels, and the median seconds per crop native vs pyramid (the second read of each crop, so file caches are warm
for both).
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "fine_bs"))
from nadir import thermal  # noqa: E402
from nadir.geo import utm_to_latlon  # noqa: E402

CASES = [(0.5, 600.0), (1.0, 1200.0), (2.0, 2000.0), (3.0, 2500.0), (4.0, 3000.0), (6.0, 3500.0), (8.0, 4000.0)]     # (matching gsd m/px, crop side m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("name")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pd = os.environ.pop("NADIR_CROP_PYRAMID", None)
    assert pd, "set NADIR_CROP_PYRAMID"
    native = thermal.ThermalMap(a.root, a.name)
    os.environ["NADIR_CROP_PYRAMID"] = pd
    pyr = thermal.ThermalMap(a.root, a.name)
    assert pyr.pyr, "pyramid not loaded (meta mismatch or missing folder)"
    rng = np.random.default_rng(a.seed)
    print(f"map {a.name}: {native.h} x {native.w} at {native.res_x} m, pyramid levels {sorted(pyr.pyr)}")
    for gsd, side in CASES:
        diffs, tn, tp = [], [], []
        for _ in range(a.n):
            m = side / native.res_x
            r = rng.uniform(m, native.h - m)
            c = rng.uniform(m, native.w - m)
            la, lo = utm_to_latlon([native.x0 + c * native.res_x], [native.y0 - r * native.res_y])
            la, lo = float(np.asarray(la).ravel()[0]), float(np.asarray(lo).ravel()[0])
            for mp, ts in ((native, tn), (pyr, tp)):
                mp.crop(la, lo, side, side, gsd)            # warm the file cache
                t0 = time.perf_counter()
                out = mp.crop(la, lo, side, side, gsd)
                ts.append(time.perf_counter() - t0)
                if mp is native:
                    a0 = out
                else:
                    diffs.append(np.abs(a0.astype(np.int16) - out.astype(np.int16)).ravel())
        dd = np.concatenate(diffs)
        print(f"gsd {gsd:3.1f} m, crop {side:5.0f} m ({round(side / gsd)} px): mean |diff| {dd.mean():.3f}, p99 {np.percentile(dd, 99):.0f}, "
              f"> 2 levels {100 * (dd > 2).mean():.2f} %, native {1000 * np.median(tn):7.1f} ms, pyramid {1000 * np.median(tp):7.1f} ms "
              f"(x{np.median(tn) / max(np.median(tp), 1e-6):.1f})")


if __name__ == "__main__":
    main()
