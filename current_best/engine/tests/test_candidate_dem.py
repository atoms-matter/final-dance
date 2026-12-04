"""Candidate-DEM coarse scale (cfg coarse_candidate_dem "lean"): config gate, the height ratio, and Locator._scale_sweep.

Synthetic only: no map, no DEM raster, no GPU. The locator test drives _scale_sweep with fakes, so it checks the
decision logic (when the predicted sweep runs, when it is kept, when the seed sweep is restored), not scores.
python -m unittest tests/test_candidate_dem.py
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENG = HERE.parent
sys.path[:0] = [str(ENG), str(ENG / "fine_bs")]

from coarse.rankers.dino_tokens import Locator      # noqa: E402
from nadirx import coarse as CO                     # noqa: E402
from nadirx import pipeline as PL                   # noqa: E402


def locator(**over):
    """A Locator with only the cfg _scale_sweep reads: no __init__, no weights, no device."""
    o = Locator.__new__(Locator)
    cfg = dict(hyp_yaw=[-10.0, 0.0, 10.0], hyp_scale=[1.0], ref_yaw=[0], ref_scale=[1.0],
               polarity=True, polarity_from="all")
    cfg.update(over)
    o.cfg = cfg
    return o


class ScaleSweep(unittest.TestCase):
    def setUp(self):
        self.swept = []
        self.calls = []
        self.win = True
        self.tensors = ("Pc", "mk", "Sh")
        self.seed = ((3.0, 0.0, 1.0, False), self.tensors)
        self.state = dict(pool=[(3.0, 0.0, 1.0, False)], best=self.seed)

    def hyp(self, pairs):
        self.swept.append(pairs)
        if self.win:
            entry = (9.0, pairs[0][0], pairs[0][1], False)
            self.state["best"], self.state["pool"] = (entry, self.tensors), [entry]

    @staticmethod
    def answer(Pc, mk, Sh):
        return ([] if Pc == "empty" else [(1.0, 2.0)]), 1.0

    def predict(self, scale):
        def f(seed):
            self.calls.append(seed)
            return scale
        return f

    def run_sweep(self, **cfg):
        o = locator(**cfg)
        o._scale_sweep({"reported": []}, self.state, self.hyp, self.answer)
        return o

    def test_no_hook_means_no_second_sweep(self):
        self.run_sweep()
        self.assertEqual(self.swept, [])
        self.assertIs(self.state["best"], self.seed)

    def test_missing_elevation_or_dem_returns_none(self):
        self.run_sweep(predict_seed_scale=self.predict(None))
        self.assertEqual(self.swept, [])
        self.assertEqual(self.calls, [(1.0, 2.0)])      # it saw the reported/seed spot, then declined
        self.assertIs(self.state["best"], self.seed)

    def test_unit_scale_is_a_no_op(self):
        self.run_sweep(predict_seed_scale=self.predict(1.0))
        self.assertEqual(self.swept, [])
        self.assertIs(self.state["best"], self.seed)

    def test_predicted_sweep_runs_on_its_own_and_wins(self):
        self.run_sweep(predict_seed_scale=self.predict(1.2))
        self.assertEqual(self.swept, [[(-10.0, 1.2), (0.0, 1.2), (10.0, 1.2)]])     # headings kept, one scale
        self.assertEqual(self.state["best"][1], self.tensors)
        self.assertEqual(self.state["pool"], [(9.0, -10.0, 1.2, False)])

    def test_empty_predicted_sweep_with_a_reported_answer_stands(self):
        self.win = False
        o = locator(predict_seed_scale=self.predict(1.2))
        o._scale_sweep({"reported": [(5.0, 6.0)]}, self.state, self.hyp, self.answer)
        self.assertEqual(len(self.swept), 1)
        self.assertIsNone(self.state["best"])          # the reported answer is used, not the seed sweep
        self.assertEqual(self.calls, [(1.0, 2.0)])

    def test_empty_predicted_sweep_restores_the_seed(self):
        self.win = False
        self.run_sweep(predict_seed_scale=self.predict(1.2))
        self.assertIs(self.state["best"], self.seed)
        self.assertEqual(self.state["pool"], [(3.0, 0.0, 1.0, False)])
        self.assertEqual(self.calls, [(1.0, 2.0), None])      # predict(None) records the failed attempt

    def test_seed_comes_from_the_reported_answer_when_the_sweep_is_empty(self):
        self.state = dict(pool=[], best=None)
        o = locator(predict_seed_scale=self.predict(1.2))
        o._scale_sweep({"reported": [(7.0, 8.0)]}, self.state, self.hyp, self.answer)
        self.assertEqual(self.calls, [(7.0, 8.0)])

    def test_rejects_a_scale_grid(self):
        with self.assertRaises(ValueError):
            self.run_sweep(hyp_scale=[0.93, 1.0, 1.07], predict_seed_scale=self.predict(1.2))

    def test_rejects_refinement(self):
        with self.assertRaises(ValueError):
            self.run_sweep(ref_yaw=[-5, 0, 5], predict_seed_scale=self.predict(1.2))

    def test_rejects_other_polarity_modes(self):
        with self.assertRaises(ValueError):
            self.run_sweep(polarity_from="reported", predict_seed_scale=self.predict(1.2))


class ConfigGate(unittest.TestCase):
    def test_off_spellings(self):
        for v in (None, False, "off", "none"):
            self.assertIsNone(CO.check_candidate_dem(dict(coarse_candidate_dem=v)))

    def test_lean(self):
        self.assertEqual(CO.check_candidate_dem(dict(coarse_candidate_dem="lean")), "lean")

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            CO.check_candidate_dem(dict(coarse_candidate_dem="two_pass"))

    def test_needs_all_polarities(self):
        with self.assertRaises(ValueError):
            CO.check_candidate_dem(dict(coarse_candidate_dem="lean", sweep_polarity="reported"))


class HeightRatio(unittest.TestCase):
    def test_basic(self):
        self.assertAlmostEqual(PL.candidate_scale(100.0, 500.0, 150.0), 4.5)     # 100 + 500 - 150 = 450 m over a 100 m alt
        self.assertAlmostEqual(PL.candidate_scale(1000.0, 200.0, 200.0), 1.0)

    def test_no_data(self):
        self.assertIsNone(PL.candidate_scale(100.0, None, 150.0))
        self.assertIsNone(PL.candidate_scale(100.0, 500.0, None))
        self.assertIsNone(PL.candidate_scale(0.0, 500.0, 150.0))      # alt must be positive
        self.assertIsNone(PL.candidate_scale(None, 500.0, 150.0))

    def test_implausible_height(self):
        self.assertIsNone(PL.candidate_scale(100.0, 500.0, 950.0))     # 350 m below the aircraft
        self.assertIsNone(PL.candidate_scale(100.0, 500.0, 420.0, min_frac=2.0))     # 180 m, inside twice the alt
        self.assertAlmostEqual(PL.candidate_scale(100.0, 500.0, 420.0), 1.8)


class Wiring(unittest.TestCase):
    """Pipeline._coarse_candidate_dem installs the hook for exactly one call and logs what it attempted."""

    def pipeline(self, cam, base=100.0):
        pl = PL.Pipeline.__new__(PL.Pipeline)
        pl.cfg = dict(coarse_candidate_dem_min_frac=0.25)
        pl.dem_dir = "stub"
        pl._dems = {}
        pl._dem_obj = lambda path=None: type("D", (), {"ground": staticmethod(lambda lat, lon: 150.0)})()
        seen = {}

        class Coarse:
            def __init__(self):
                self.loc_sweep = type("L", (), {"cfg": dict(hyp_scale=[1.0])})()

            def locate(self, f, px, py, err):
                hook = self.loc_sweep.cfg.get("predict_seed_scale")
                seen["during"] = hook
                seen["scale"] = None if hook is None else hook((10.0, 20.0))
                return dict(q1=[], t={}, z_sweep=None)

        pl.coarse = Coarse()
        pl.coarse.scene = type("S", (), {"to_ll": staticmethod(lambda x, y: (27.0, 71.0))})()
        return pl, dict(cam=cam, h=base), seen

    def test_hook_lives_for_one_call_and_predicts(self):
        pl, f, seen = self.pipeline(dict(alt_takeoff_pt_dem=500.0))
        diag = {}
        c = pl._coarse_candidate_dem(f, 0.0, 0.0, None, diag)
        self.assertIsNotNone(seen["during"])                       # present inside the call
        self.assertNotIn("predict_seed_scale", pl.coarse.loc_sweep.cfg)   # and gone after it
        self.assertAlmostEqual(seen["scale"], 4.5)                 # 100 + 500 - 150 = 450 m over a 100 m alt
        self.assertAlmostEqual(c["scale_prediction"], 450.0)
        self.assertEqual(c["prediction_seed"], [10.0, 20.0])

    def test_missing_takeoff_elevation_installs_nothing(self):
        pl, f, seen = self.pipeline(dict(alt_takeoff_pt_dem=0.0, _takeoff_missing=True))
        diag = {}
        c = pl._coarse_candidate_dem(f, 0.0, 0.0, None, diag)
        self.assertIsNone(seen["during"])
        self.assertNotIn("scale_prediction", c)

    def test_predict_none_removes_the_attempt_record(self):
        pl, f, seen = self.pipeline(dict(alt_takeoff_pt_dem=500.0))
        diag = {}
        pl._coarse_candidate_dem(f, 0.0, 0.0, None, diag)      # the hook records 450 m
        self.assertIn("scale_prediction", diag)
        seen["during"](None)                                    # Locator._scale_sweep's empty-sweep revert
        self.assertNotIn("scale_prediction", diag)
        self.assertIn("scale_attempt", diag)

    def test_ground_hole_gives_no_scale(self):
        pl, f, seen = self.pipeline(dict(alt_takeoff_pt_dem=500.0))
        pl._dem_obj = lambda path=None: type("D", (), {"ground": staticmethod(lambda lat, lon: None)})()
        diag = {}
        c = pl._coarse_candidate_dem(f, 0.0, 0.0, None, diag)
        self.assertIsNone(seen["scale"])
        self.assertNotIn("scale_prediction", c)


if __name__ == "__main__":
    unittest.main()
