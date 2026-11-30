"""Coarse-final as a default-off FALLBACK (cfg coarse_fallback): runs only for a frame still unanswered after LoFTR + gsd_retry (+ the other late stages) and answers only when the confidence z of
the photo's best spot is >= z_min (5.1, fixed as picked on half A + 60 hard negatives and confirmed on half B + the other 60: 0 beyond 8 sigma, 0 hard-negative accepts; CARTOSAT_EXPERIMENTS.md).

The token search is the DINOv2-B block-9 value-token localiser of coarse-final (branch spider-coarse-finetuning @ da78432), as reorganised in atoms-matter/MVP_Orin (vendored in nadir/coarse/): the map
as a store of 128-channel int8 tokens per zoom level (built once by scripts/build_coarse_store.py into REF/coarse_store/L<level>), the photo made into a nadir north-up canvas with its reported
attitude, centred correlation over the prior circle, robust re-rank of the 200 best spots; confidence z = how far the best spot stands above the other 199. Reported-metadata path only (no heading /
scale search: 14 s median on the laptop). The answer is the UAV's nadir point; the position is returned as latitude / longitude.

cfg coarse_fallback = {"z_min": 5.1, "dir": REF/coarse_store, "min_remaining": 4.0 (s left on the clock), "margin_m": 1500.0 (map kept around the prior circle), "fft_cache": false}."""
import math
import os
import time
from pathlib import Path

import numpy as np


class CoarseFallback:
    def __init__(self, ref, cfg, map_name="d1", prior_radius_m=5000.0):
        """Cheap: the DINOv2 net and the map reader are built on the first locate(), so a run that never needs the fallback pays nothing for it."""
        self._args = (ref, cfg, map_name, prior_radius_m)
        self.torch = None
        self.cfg = dict(cfg)
        self.z_min = float(self.cfg.get("z_min", 5.1))
        self.dir = Path(self.cfg.get("dir") or Path(ref) / "coarse_store")
        self.min_remaining = float(self.cfg.get("min_remaining", 4.0))
        self.margin = float(self.cfg.get("margin_m", 1500.0))
        self.prior_radius_m = float(prior_radius_m)
        self.early_below_m = None if self.cfg.get("early_below_m") is None else float(self.cfg["early_below_m"])  # frames lower than this get the search BEFORE the matching stages (default off = only as the last resort, if time is left)
        if self.early_below_m is not None:
            self._load()  # the net is needed on most low frames; load it at start-up, not inside a frame's budget

    def _load(self):
        ref, cfg, map_name, prior_radius_m = self._args
        import torch
        from nadir.coarse import dino_tokens as DT
        from nadir.coarse.map_reader import Pan
        from nadir.extra_desc import dinov2_local
        self.torch, self.DT = torch, DT
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = torch.hub.load(dinov2_local(), DT.DEFAULTS["hub"], source="local").to(self.dev).eval().requires_grad_(False)
        self.ext = DT.Dino(DT.DEFAULTS["hub"], [DT.DEFAULTS["facet"]], self.dev, net=net)
        self.scene = Pan(str(Path(ref) / "reference_map" / map_name / "ref.tif"), "pan", (1, 2, 3), None)
        self.pcas = {}
        self.loc = DT.Locator(self.ext, self.pcas, DT.DEFAULTS["facet"], self.dev, dict(search=("always" if self.cfg.get("search_hyp") else "off"), **(self.cfg.get("search_hyp") or {}), fft_cache=bool(self.cfg.get("fft_cache", False)), n_out=5, flat_tau=self.cfg.get("flat_tau"), flat_min_frac=self.cfg.get("flat_min_frac", 0.0)))

    def levels(self):
        return sorted(int(p.name[1:]) for p in self.dir.glob("L*") if (p / "meta.json").exists())

    def _frame(self, rec):
        cam, att = rec["camera"], rec["attitude_deg"]
        h, f_px = float(rec["height_agl_m"]), float(cam["f_px"])
        c = dict(cam_fx=f_px, cam_fy=f_px, cam_cx=float(cam["cx"]), cam_cy=float(cam["cy"]), yaw=float(att["yaw"]), pitch=float(att["pitch"]), roll=float(att["roll"]), undistorted=True)
        return dict(key=rec["name"], kind="dev", cam=c, path=rec["image"], lat=float(rec["prior_lat"]), lon=float(rec["prior_lon"]), gsd=max(h, 1.0) / f_px, h=h, night=False)

    def locate(self, rec):
        """-> dict(lat, lon, z, level, s) for the best spot, or None (no store level, no prior, no spot). Never raises on a CUDA out-of-memory: it retries once with a smaller map margin."""
        if rec.get("prior_lat") is None:
            return None
        if self.torch is None:
            self._load()
        torch, DT = self.torch, self.DT
        t0 = time.perf_counter()
        f = self._frame(rec)
        level = DT.level_of(f["gsd"])
        sdir = self.dir / f"L{level}"
        if not (sdir / "meta.json").exists():
            return dict(z=None, level=level, error="no store level")
        px, py = (float(v[0]) for v in self.scene.to_map([f["lat"]], [f["lon"]]))
        if DT.DEFAULTS["facet"] not in self.pcas:
            self.pcas[DT.DEFAULTS["facet"]] = DT.Store.load_pca(sdir, self.dev)
        DT.PRIOR_M = self.prior_radius_m  # the search circle (the engine's prior radius)
        from nadir.coarse.photo import reach
        top = max(DT.DEFAULTS["hyp_scale"]) * max(DT.DEFAULTS["ref_scale"])
        out = None
        for margin in (self.margin, 500.0):
            try:
                far = reach(f, DT.mpp_of(level), self.ext.cell, top)
                st = DT.Store.load_crop(sdir, px, py, self.prior_radius_m + min(margin, far))
                if st is None:
                    return dict(z=None, level=level, error="prior outside the store")
                with torch.no_grad():
                    r = self.loc.locate(f, self.scene, st, px, py, {})
                out = r
                break
            except torch.cuda.OutOfMemoryError:
                st = None
                torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        if out is not None and out.get("declined"):
            return dict(z=None, level=level, error="flat frame", info_frac=out.get("info_frac"))
        if out is None or not out.get("reported"):
            return dict(z=None, level=level, error="no spot or out of memory")
        use_s = bool(out.get("searched")) and self.cfg.get("search_hyp")   # cfg search_hyp (small search): the winner of the few heading / scale hypotheses replaces the reported-metadata peaks
        pk = out["searched"] if use_s else out["reported"]
        zz = out["z_searched"] if use_s else out["z_reported"]
        from rasterio.warp import transform
        xs, ys = [q[0] for q in pk], [q[1] for q in pk]
        lons, lats = transform(self.scene.crs, "EPSG:4326", xs, ys)
        return dict(lat=float(lats[0]), lon=float(lons[0]), z=float(zz), peaks=[(float(a), float(b)) for a, b in zip(lats, lons)], info_frac=out.get("info_frac"), level=level, s=round(time.perf_counter() - t0, 3))
