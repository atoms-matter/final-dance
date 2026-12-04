"""Build the crop pyramid that fine_bs/nadir/thermal.py ThermalMap reads when NADIR_CROP_PYRAMID is set.

  python tools/v2/build_crop_pyramid.py <fine root (the folder holding reference_map/<name>/ref.tif)> <name> <out folder> [--levels 4]

Writes <out>/<name>/L1.npy .. L<levels>.npy (uint8, uncompressed, memory-mappable) and meta.json. Level k is the native grey map averaged over
2^k x 2^k blocks (each level is the 2 x 2 mean of the one below, rounded half up), so level k has gsd 2^k x native and its pixel (i, j) covers
native pixels [2^k i, 2^k (i + 1)) x [2^k j, 2^k (j + 1)); odd last rows / columns are dropped. Native 0 (nodata) is averaged like any value.
Why: at 2 km altitude a fine-stage crop covers ~3.5 km; the native 0.5 m tif (deflate tiles) then means decompressing ~750 tiles and shrinking
~49 M pixels per crop on the Orin's CPU, which the board logs show as up to ~12 s per frame of fine time spent waiting for crops.
"""
import argparse
import json
import os
import time

import numpy as np
import tifffile
import zarr


def half(a):
    """(2h, 2w) uint8 -> (h, w) uint8, 2 x 2 mean rounded half up."""
    h, w = a.shape[0] // 2, a.shape[1] // 2
    s = a[:2 * h, :2 * w].astype(np.uint16)
    s = s[0::2, 0::2] + s[1::2, 0::2] + s[0::2, 1::2] + s[1::2, 1::2]
    return ((s + 2) >> 2).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("name")
    ap.add_argument("out")
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--strip", type=int, default=4096, help="native rows per read (a multiple of 2^levels)")
    a = ap.parse_args()
    tif = os.path.join(a.root, "reference_map", a.name, "ref.tif")
    t = tifffile.TiffFile(tif)
    tags = t.pages[0].tags
    res = [float(v) for v in tags["ModelPixelScaleTag"].value[:2]]
    x0, y0 = [float(v) for v in tags["ModelTiepointTag"].value[3:5]]
    z = zarr.open(tifffile.imread(tif, aszarr=True), mode="r")
    H, W = z.shape[:2]
    assert z.ndim == 2, f"expected a single-band grey map, got shape {z.shape}"
    d = os.path.join(a.out, a.name)
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    step = a.strip - a.strip % (2 ** a.levels)
    outs = {}
    for k in range(1, a.levels + 1):
        outs[k] = np.lib.format.open_memmap(os.path.join(d, f"L{k}.npy"), mode="w+", dtype=np.uint8, shape=(H >> k, W >> k))
    for r in range(0, H, step):
        cur = np.asarray(z[r:min(r + step, H), :])
        rk = r
        for k in range(1, a.levels + 1):
            cur = half(cur)
            rk //= 2
            n = min(cur.shape[0], outs[k].shape[0] - rk)
            if n > 0:
                outs[k][rk:rk + n, :cur.shape[1]] = cur[:n, :outs[k].shape[1]]
        print(f"rows {r}..{min(r + step, H)} of {H}  {time.time() - t0:.0f} s", flush=True)
    for o in outs.values():
        o.flush()
    meta = dict(name=a.name, source=os.path.abspath(tif), shape=[H, W], res=res, x0=x0, y0=y0, levels=list(range(1, a.levels + 1)),
                method="each level = 2 x 2 mean of the level below, rounded half up; odd edge dropped", seconds=round(time.time() - t0, 1),
                sizes={k: list(o.shape) for k, o in outs.items()})
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    print("wrote", d, json.dumps(meta["sizes"]), f"{meta['seconds']} s")


if __name__ == "__main__":
    main()
