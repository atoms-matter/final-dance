"""Keep proposal coordinates and the final pose diagnostics intact."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nadir import oblique
from nadir.ir_engine import Engine


class ProvisionalPoseTests(unittest.TestCase):
    def setUp(self):
        self.engine = object.__new__(Engine)
        self.engine.cfg = {"oblique": "b"}
        self.engine.dem = None
        self.engine._tl = SimpleNamespace()
        self.engine._hnote = {}
        self.engine.height_variants = lambda *args: {"ray_scale_raw": 1.25}
        rectifier = SimpleNamespace(R=np.eye(3), centre=(50.0, 50.0),
                                    axis_ne=np.array([10.0, 20.0]), valid_fraction=1.0)
        tile = {"lat_min": 0.0, "lat_max": 0.01, "lon_min": 0.0, "lon_max": 0.01}
        self.best = {"rq": rectifier, "res": {"H": np.eye(3)}, "tile": tile, "shape": (100, 100),
                     "g": 1.0, "inl": 200, "rank": 1, "stage": "top5", "policy": "grid"}

    def test_ray_proposal_skips_diagnostic_pnp(self):
        with patch.object(oblique, "position_pnp", return_value={"lat": 1.0, "lon": 2.0}) as pnp:
            provisional = self.engine.result_oblique(self.best, {}, {}, final=False)
            pnp.assert_not_called()
            with patch.object(oblique, "position_ray", wraps=oblique.position_ray) as ray:
                final = self.engine.result_oblique(self.best, {}, {}, final=True)
                self.assertEqual(ray.call_count, 3)  # emitted, given, and matched height
            pnp.assert_called_once()
        self.assertEqual(provisional, {k: v for k, v in final.items() if k != "debug"})
        self.assertEqual(final["debug"]["answer"]["pnp"], {"lat": 1.0, "lon": 2.0})
        self.assertEqual(final["debug"]["answer"]["used"], "ray")

    def test_proposal_uses_pnp_when_configured(self):
        for settings in ({"oblique": "c"}, {"oblique": "b", "pnp_min_tilt_deg": 1.0}):
            with self.subTest(settings=settings):
                self.engine.cfg = settings
                self.best["rq"].R[2, 2] = 0.99
                with patch.object(oblique, "position_pnp", return_value={"lat": 1.0, "lon": 2.0}) as pnp:
                    out = self.engine.result_oblique(self.best, {}, {}, final=False)
                    pnp.assert_called_once()
                self.assertEqual((out["latitude"], out["longitude"]), (1.0, 2.0))
