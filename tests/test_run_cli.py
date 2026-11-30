import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nadir import run


class RunCliTests(unittest.TestCase):
    def test_rows_in_listed_order_one_per_image(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "queries.json").write_text(json.dumps([{"name": "b", "image": "b.jpg"}, {"name": "a", "image": "a.jpg", "op": "nan"}, {"name": "b", "image": "c.jpg", "op": "hang"}]))
            out = d / "o" / "out.csv"
            run.main(["--reference", str(d), "--input", str(d), "--output", str(out), "--engine", "fake_engine:make", "--budget", "0.3", "--startup-timeout", "20"])
            rows = list(csv.DictReader(out.open()))
            self.assertEqual([r["name"] for r in rows], ["b", "a", "b"])  # the listed order, duplicates kept
            self.assertEqual([r["status"] for r in rows], ["matched", "no_match", "no_match"])  # a NaN position and a timeout are no_match rows
            self.assertEqual(list(rows[0].keys()), ["name", "status", "latitude", "longitude", "confidence"])
            t = json.loads(Path(str(out) + ".timing.json").read_text())
            self.assertEqual(len(t["rows"]), 3)
            self.assertIn("startup_s", t["startup_events"][0])  # the startup is reported separately from the per-image seconds
            self.assertEqual(t["rows"][2]["reason"], "timeout")
            self.assertLess(t["rows"][2]["inference_s"], 1.5)

    def test_manifest_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "queries.json").write_text(json.dumps({"q1": {"image": "x.png"}}))
            rows = run.read_manifest(d)
            self.assertEqual(rows[0]["name"], "q1")
            self.assertEqual(rows[0]["image"], str(Path(d) / "x.png"))


if __name__ == "__main__":
    unittest.main()
