"""Per-query gradient-map retrieval scores with the map prepared once (the online form of scripts/cfog_rank.py and scripts/structural_rank.py, same arithmetic):
the map is resampled to `gsd`, turned into oriented-gradient channels (CFOG or the structural ranker) and kept on the GPU; a query (north-up, 1 m/px) is correlated with it by a
masked normalised cross-correlation and a tile's score is the best correlation with the query CENTRE inside the tile box.
With a prior the correlation runs over the window of the candidate tiles (as the batch scripts do without --whole-map), without one over the whole map.
Memory: with a prior only the channels are kept; without one the map's FFT instead (the channels are freed after it).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cfog_rank as cr
import structural_rank as sr

from nadir.geo import dist_to_bounds_m, latlon_to_px, meters_per_deg

dev = "cuda"


def strip_crop(m, lat_c, lon_c, width_m, height_m, gsd, rows=1000):
    """ThermalMap.crop of the whole map in horizontal strips: one crop builds several float64 lat/lon/UTM meshes of the output size, which for a 20 km map at 2 m is ~8 x 0.8 GB."""
    from nadir.geo import offset_latlon
    W, H = round(width_m / gsd), round(height_m / gsd)
    out = np.zeros((H, W, 3), np.uint8)
    for r0 in range(0, H, rows):
        r1 = min(r0 + rows, H)
        la, lo = offset_latlon(lat_c, lon_c, 0.0, (H / 2 - (r0 + r1) / 2) * gsd)
        out[r0:r1] = m.crop(la, lo, width_m, (r1 - r0) * gsd, gsd)
    return out


def lean_features(kind, gray, rows=500, halo=8):
    """The map's oriented-gradient channels as fp16 (bins, H, W), computed in strips with a halo (cfog is per-pixel local, so the result equals the whole-image one up to fp16 rounding; the
    structural z-score needs the whole-channel mean / std: raw strips, then a normalising pass). The whole-image float32 versions peak at ~7 GB for a 20 km map at 2 m."""
    H, W = gray.shape
    bins = 9 if kind == "cfog" else 8
    out = np.empty((bins, H, W), np.float16)
    sm = np.zeros(bins)
    sq = np.zeros(bins)
    for r0 in range(0, H, rows):
        r1 = min(r0 + rows, H)
        a, b = max(0, r0 - halo), min(H, r1 + halo)
        g = gray[a:b]
        f = cr.cfog(g, 9, 1.0) if kind == "cfog" else sr.structural(g, 8, 3, 0.0, "none")
        f = f[:, r0 - a:r0 - a + (r1 - r0)]
        out[:, r0:r1] = f
        if kind != "cfog":
            sm += f.reshape(bins, -1).sum(1)
            sq += (f.astype(np.float64) ** 2).reshape(bins, -1).sum(1)
    if kind != "cfog":
        n = H * W
        mean = sm / n
        std = np.sqrt(np.maximum(sq / n - mean ** 2, 0)) + 1e-6
        for c in range(bins):
            out[c] = ((out[c].astype(np.float32) - mean[c]) / std[c]).astype(np.float16)
    return out


LEAN_MAP_PIXELS = 40e6  # maps above this many feature pixels (Changsha at 2 m: 26.5 M; a 20 km map at 2 m: 100 M) are built in strips and kept as fp16 on the host


class GradientScorer:
    def __init__(self, kind, map_reader, gsd, tiles, whole_map, lean=None):
        """kind: "cfog" (9 bins, sigma 1) or "structural" (8 bins, 3x3 blur, z-score); map_reader: nadir.thermal.ThermalMap; tiles: DataFrame with lat_min/lat_max/lon_min/lon_max."""
        self.kind, self.gsd, self.whole_map = kind, gsd, whole_map
        m = map_reader
        lat_c, lon_c = (m.lat_min + m.lat_max) / 2, (m.lon_min + m.lon_max) / 2
        mlat, mlon = meters_per_deg(lat_c)
        wm, hm = (m.lon_max - m.lon_min) * mlon, (m.lat_max - m.lat_min) * mlat
        self.lean = (wm / gsd) * (hm / gsd) > LEAN_MAP_PIXELS if lean is None else bool(lean)
        img = strip_crop(m, lat_c, lon_c, wm, hm, gsd) if self.lean else m.crop(lat_c, lon_c, wm, hm, gsd)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        del img
        self.feat = lambda g: cr.cfog(g, 9, 1.0) if kind == "cfog" else sr.structural(g, 8, 3, 0.0, "zscore")
        if self.lean:  # fp16 on the host (a 20 km map at 2 m is 3.6 GB per feature set in float32, three sets do not fit the GPU); the prior window goes to the GPU per query
            f = torch.from_numpy(lean_features(kind, gray))
            if whole_map:
                f = f.to(dev).float()
        else:
            f = torch.from_numpy(self.feat(gray)).to(dev)
        self.b = dict(lat_min=m.lat_min, lat_max=m.lat_max, lon_min=m.lon_min, lon_max=m.lon_max)
        self.H0, self.W0 = f.shape[1:]
        self.x0, self.y0 = latlon_to_px(tiles.lat_max.values, tiles.lon_min.values, self.b, self.W0, self.H0)
        self.x1, self.y1 = latlon_to_px(tiles.lat_min.values, tiles.lon_max.values, self.b, self.W0, self.H0)
        self.T = tiles
        if whole_map:
            self.Fm, self.Fsq, self.shape = cr.map_fft(f)
            self.f = None
        else:
            self.f = f
        del f, gray
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def query_feat(self, bgr, gsd_q, gsd_map=None):
        s = gsd_q / (gsd_map or self.gsd)  # gsd_map = the (pooled) feature resolution when the correlation runs coarser than the stored map features
        img = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        mask = cv2.erode((img.max(2) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        return torch.from_numpy(self.feat(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))).to(dev), torch.from_numpy(mask).to(dev)

    def score(self, bgr, gsd_q, prior=None, radius_m=5000.0, pool_max=1):
        """Scores of every tile (-inf where not scored: outside the prior window); `bgr` = the north-up query image (3 channels as cv2.imread gives it).
        pool_max > 1 and a query coarser than the stored features (with a prior window): the window is average-pooled by f = min(pool_max, gsd_q // gsd) and the query is NOT upsampled to the map
        resolution (a 5 km footprint upsampled to 2 m/px plus a 10 km prior window does not fit the GPU); the correlation then runs at gsd * f. Otherwise unchanged."""
        f_pool = int(min(pool_max, max(1, gsd_q // self.gsd))) if (pool_max > 1 and prior is not None and not self.whole_map) else 1
        if f_pool > 1:
            return self._score_pooled(bgr, gsd_q, prior, radius_m, f_pool)
        qf, mask = self.query_feat(bgr, gsd_q)
        h, w = mask.shape
        T = self.T
        if prior is None:
            js = np.arange(len(T))
            ya = xa = 0
            ncc = cr.masked_ncc(self.Fm, self.Fsq, self.shape, qf, mask, self.H0, self.W0)
        else:
            if self.whole_map:
                raise ValueError("a scorer built without the channels (whole_map=True) cannot use a prior window")
            js = np.flatnonzero(dist_to_bounds_m(prior[0], prior[1], T.lat_min.values, T.lat_max.values, T.lon_min.values, T.lon_max.values) <= radius_m)
            if len(js) == 0:
                return np.full(len(T), -np.inf, np.float32)
            ya, xa = max(0, int(self.y0[js].min()) - h // 2 - 1), max(0, int(self.x0[js].min()) - w // 2 - 1)
            yb, xb = min(self.H0, int(np.ceil(self.y1[js].max())) + h + 1), min(self.W0, int(np.ceil(self.x1[js].max())) + w + 1)
            Fm, Fsq, shape = cr.map_fft(self.f[:, ya:yb, xa:xb].to(dev).float())
            ncc = cr.masked_ncc(Fm, Fsq, shape, qf, mask, yb - ya, xb - xa)
        full = torch.full((self.H0, self.W0), -float("inf"), device=dev)
        full[ya + h // 2:ya + h // 2 + ncc.shape[0], xa + w // 2:xa + w // 2 + ncc.shape[1]] = ncc
        vals = []  # one device -> host copy per query
        for j in js:
            a, b2, c, d = (int(max(0, np.floor(self.y0[j]))), int(np.ceil(self.y1[j])), int(max(0, np.floor(self.x0[j]))), int(np.ceil(self.x1[j])))
            vals.append(full[a:b2, c:d].max() if b2 > a and d > c else full.new_tensor(-float("inf")))
        out = np.full(len(T), -np.inf, np.float32)
        out[js] = torch.stack(vals).cpu().numpy()
        return out

    def _score_pooled(self, bgr, gsd_q, prior, radius_m, f):
        qf, mask = self.query_feat(bgr, gsd_q, self.gsd * f)
        h, w = mask.shape
        T = self.T
        js = np.flatnonzero(dist_to_bounds_m(prior[0], prior[1], T.lat_min.values, T.lat_max.values, T.lon_min.values, T.lon_max.values) <= radius_m)
        if len(js) == 0:
            return np.full(len(T), -np.inf, np.float32)
        ya, xa = max(0, int(self.y0[js].min()) - h * f // 2 - 1), max(0, int(self.x0[js].min()) - w * f // 2 - 1)
        yb, xb = min(self.H0, int(np.ceil(self.y1[js].max())) + h * f + 1), min(self.W0, int(np.ceil(self.x1[js].max())) + w * f + 1)
        ya, xa = ya - ya % f, xa - xa % f
        yb, xb = ya + (yb - ya) // f * f, xa + (xb - xa) // f * f
        win = torch.stack([torch.nn.functional.avg_pool2d(self.f[c, ya:yb, xa:xb].to(dev).float()[None, None], f)[0, 0] for c in range(self.f.shape[0])])  # one channel at a time: the memory fix
        Hp, Wp = win.shape[1:]
        Fm, Fsq, shape = cr.map_fft(win)
        del win
        ncc = cr.masked_ncc(Fm, Fsq, shape, qf, mask, Hp, Wp)
        full = torch.full((self.H0 // f + 2, self.W0 // f + 2), -float("inf"), device=dev)
        oy, ox = ya // f + h // 2, xa // f + w // 2
        full[oy:oy + ncc.shape[0], ox:ox + ncc.shape[1]] = ncc
        vals = []
        for j in js:
            a, b2, c, d = (int(max(0, np.floor(self.y0[j] / f))), int(np.ceil(self.y1[j] / f)), int(max(0, np.floor(self.x0[j] / f))), int(np.ceil(self.x1[j] / f)))
            vals.append(full[a:b2, c:d].max() if b2 > a and d > c else full.new_tensor(-float("inf")))
        out = np.full(len(T), -np.inf, np.float32)
        out[js] = torch.stack(vals).cpu().numpy()
        return out
