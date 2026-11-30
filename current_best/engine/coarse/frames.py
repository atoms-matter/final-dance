"""Frames in the organiser dev format from many flight lines, each with its own map (arena `devfmt`).

Built for the synthetic HyTES set (make_frames.py + to_pan.py), laid out as
    <root>/regions/<line>/images/*.png            frames
    <root>/regions/<line>/images/metadata.csv     dev columns per line (fallback)
    <root>/regions/<line>/map_pan.tif             1-band 11-bit pseudo-pan map
    <root>/<manifest>.csv or .parquet             optional: all frames, with path, map, split, region, site, map_source, ...
If a manifest with columns path, map, split and lat_gtruth sits directly in <root>, it is used (paths relative to <root>),
so the 80 % map-cover filter and the train / test split are respected. Otherwise every images/metadata.csv under <root>
is read and paired with map_pan.tif in its line folder.

cfg keys: manifest (file name relative to <root>; default: auto-detect), split (default "test"; "all" = no filter), alt_min, alt_max (m, the CSV's alt), map_source (e.g. "naip"),
site (one site name), sites (list of site names to keep), exclude_sites (list to drop), map_name (fallback layout only, default map_pan.tif).
"""
import math
from pathlib import Path

import pandas as pd

from coarse.common import PRIOR_M, u01

NEED = {"path", "map", "split", "lat_gtruth", "lon_gtruth", "alt", "cam_fx", "cam_fy"}


def _manifest(root):
    for p in sorted(list(root.glob("*.csv")) + list(root.glob("*.parquet"))):
        try:
            head = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, nrows=3)
        except Exception:
            continue
        if NEED <= set(head.columns):
            return p
    return None


def rows(root, cfg, log):
    """-> list of (key, image path, map path, row) for the selected frames, unsorted."""
    root = Path(root)
    lo, hi = float(cfg.get("alt_min", 0)), float(cfg.get("alt_max", 1e9))
    split = cfg.get("split", "test")
    man = root / cfg["manifest"] if cfg.get("manifest") else _manifest(root)
    out = []
    if man is not None:
        df = pd.read_parquet(man) if man.suffix == ".parquet" else pd.read_csv(man)
        log(f"devfmt: manifest {man.name}: {len(df)} frames")
        if split != "all":
            df = df[df.split == split]
        for col in ("map_source", "site"):
            if cfg.get(col):
                df = df[df[col] == cfg[col]]
        if cfg.get("sites"):
            df = df[df.site.isin(list(cfg["sites"]))]
        if cfg.get("exclude_sites"):
            df = df[~df.site.isin(list(cfg["exclude_sites"]))]
        df = df[(df.alt >= lo) & (df.alt < hi)]
        for _, r in df.iterrows():
            img, mp = root / r["path"], root / r["map"]   # r["map"], not r.map: that is pandas' Series.map
            if not mp.exists():
                log(f"devfmt: skip {r['path']} (map {r['map']} missing)")
                continue
            out.append((str(r["path"]), img, mp, r))
    else:
        log(f"devfmt: no manifest in {root}; reading every images/metadata.csv (no split filter)")
        for meta in sorted(root.rglob("metadata.csv")):
            mp = meta.parent.parent / cfg.get("map_name", "map_pan.tif")
            if meta.parent.name != "images" or not mp.exists():
                log(f"devfmt: skip {meta} (no {mp.name} beside images/)")
                continue
            df = pd.read_csv(meta)
            df = df[(df.alt >= lo) & (df.alt < hi)]
            for _, r in df.iterrows():
                out.append((f"{meta.parent.parent.name}/{r.filename}", meta.parent / r.filename, mp, r))
    assert out, f"devfmt: no frames (split {split}, alt {lo:g}-{hi:g}) under {root}"
    return out


def frames(root, cfg, n, log):
    """-> list of frame dicts in the dev-frame form both search releases use."""
    rs = sorted(rows(root, cfg, log), key=lambda t: u01(t[0], "pick"))[:n]
    log(f"devfmt: {len(rs)} frames from {len({str(t[2]) for t in rs})} lines, split {cfg.get('split', 'test')}, "
        f"alt {float(cfg.get('alt_min', 0)):g}-{float(cfg.get('alt_max', 1e9)):g} m")
    return [dict(key=key, kind="dev", cam=r.to_dict(), path=img, scene=str(mp), lat=r.lat_gtruth, lon=r.lon_gtruth,
                 gsd=max(float(r.alt), 1.0) / ((r.cam_fx + r.cam_fy) / 2), h=float(r.alt), night=False)
            for key, img, mp, r in rs]


def prior(key, gx, gy):
    r, th = PRIOR_M * math.sqrt(u01(key, "r")), 2 * math.pi * u01(key, "t")
    return gx + r * math.sin(th), gy + r * math.cos(th)

