from pathlib import Path

import numpy as np


class GroundHeight:
    def __init__(self, root):
        import rasterio
        self.tiles = []
        root = Path(root)
        for p in ([root] if root.is_file() else sorted(root.glob("*.tif"))):
            with rasterio.open(p) as s:
                a = s.read(1).astype(np.float32)
                nod = s.nodata
                if nod is not None:
                    a[a == nod] = np.nan
                self.tiles.append((s.bounds, s.transform, a))
        if not self.tiles:
            raise FileNotFoundError(f"no DEM tiles (*.tif) under {root}")

    def ground(self, lat, lon):
        for b, t, a in self.tiles:
            if b.left <= lon <= b.right and b.bottom <= lat <= b.top:
                col, row = ~t * (lon, lat)
                x, y = col - 0.5, row - 0.5
                c0, r0 = min(max(int(np.floor(x)), 0), a.shape[1] - 2), min(max(int(np.floor(y)), 0), a.shape[0] - 2)
                fx, fy = min(max(x - c0, 0.0), 1.0), min(max(y - r0, 0.0), 1.0)
                q = a[r0:r0 + 2, c0:c0 + 2]
                if not np.isfinite(q).all():
                    return None
                return float(q[0, 0] * (1 - fx) * (1 - fy) + q[0, 1] * fx * (1 - fy) + q[1, 0] * (1 - fx) * fy + q[1, 1] * fx * fy)
        return None

    def ground_many(self, lat, lon):
        lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
        out = np.full(lat.shape, np.nan)
        pending = np.ones(lat.shape, dtype=bool)
        for bounds, transform, values in self.tiles:
            use = pending & (lon >= bounds.left) & (lon <= bounds.right) & (lat >= bounds.bottom) & (lat <= bounds.top)
            if not np.any(use):
                continue
            pending[use] = False
            col, row = ~transform * (lon[use], lat[use])
            x, y = col - 0.5, row - 0.5
            i = np.clip(np.floor(x).astype(int), 0, values.shape[1] - 2)
            j = np.clip(np.floor(y).astype(int), 0, values.shape[0] - 2)
            fx, fy = np.clip(x - i, 0., 1.), np.clip(y - j, 0., 1.)
            out[use] = (values[j, i] * (1-fx) * (1-fy) + values[j, i+1] * fx * (1-fy)
                        + values[j+1, i] * (1-fx) * fy + values[j+1, i+1] * fx * fy)
        return out

    def height_above_ground(self, lat, lon, h_take, takeoff_elev, min_frac=0.25):
        g = self.ground(lat, lon)
        if g is None:
            return float(h_take)
        return float(max(min_frac * h_take, h_take + takeoff_elev - g))
