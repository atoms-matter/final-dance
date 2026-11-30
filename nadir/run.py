"""Single entry point of the IR pipeline with a hard per-image deadline.

  python -m nadir.run --reference DIR --input DIR --output PATH [--budget 28] [--no-prior]      (or ./run ...)

  --reference  a directory built by scripts/build_ir_index.py (reference_map/<name>/ref.tif + index/)
  --input      the images folder with its manifest (read_manifest below: queries.json, a list of rows; the row format is provisional)
  --output     the CSV, one row per image IN THE LISTED ORDER (to_row in nadir/deadline_runner.py is the one place that knows the schema); <output>.timing.json has the
               startup time (models + map, reported separately) and per image: reason, inference seconds (decode, retrieval, crops, matching, fallback and the answer: ONE 28 s
               budget for all of it, enforced by the supervisor: a worker over the budget is terminated and replaced, a verified proposal emitted before is kept, otherwise no_match)
               and the engine's per-stage debug (stages, candidates, answer, planar-PnP estimate).
Manifest rows: name, image (relative to --input or absolute), camera, attitude_deg, height_takeoff_m, height_agl_m, optionally prior_lat / prior_lon (5 km prior).
Without a prior in every row (or with --no-prior) every tile of the map is a candidate.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nadir.deadline_runner import run_manifest


def read_manifest(folder):
    """The input adapter (provisional, like the output schema): rows of <folder>/queries.json with the image path made absolute. Rows keep their listed order."""
    folder = Path(folder)
    rows = json.loads((folder / "queries.json").read_text())
    if isinstance(rows, dict):  # {name: row} (the dev query files)
        rows = [dict(v, name=k) for k, v in rows.items()]
    for r in rows:
        r["image"] = str((folder / r["image"]) if not Path(r["image"]).is_absolute() else r["image"])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--budget", type=float, default=28.0, help="seconds per image for everything")
    ap.add_argument("--startup-timeout", type=float, default=900.0)
    ap.add_argument("--no-prior", action="store_true", help="ignore the priors: every tile of the map is a candidate")
    ap.add_argument("--config", help="json of engine settings overriding nadir/ir_default.py (position: camera | centre, centre_fallback, minima_repo, ...)")
    ap.add_argument("--engine", default="nadir.ir_engine:make")
    ap.add_argument("--scale", choices=("fixed", "adaptive"), help="matching scale: fixed 0.5 m/px (the old behaviour) or following the query's native gsd (default: nadir/ir_default.py)")
    ap.add_argument("--coarse-corr", type=int, help="max pooling factor of the retrieval correlation for large footprints (1 = off; default: nadir/ir_default.py)")
    ap.add_argument("--position", choices=("camera_foot", "pnp", "centre"), help="reported position: camera-foot ray (default), planar PnP (camera foot if it has no pose), or the ground point under the image centre")
    a = ap.parse_args(argv)
    rows = read_manifest(a.input)
    config = json.loads(Path(a.config).read_text()) if a.config else {}
    if a.coarse_corr:
        config["coarse_corr"] = a.coarse_corr
    if a.position:
        config["position"] = a.position
    if a.scale:
        config["scale"] = a.scale
    config.setdefault("whole_map", bool(a.no_prior or any(r.get("prior_lat") is None for r in rows)))
    report = run_manifest(rows, a.engine, a.reference, a.output, config, a.budget, a.startup_timeout)
    Path(a.output + ".timing.json").write_text(json.dumps(report, indent=1))
    n = sum(1 for r in report["rows"] if r["reason"] != "completed")
    print(f"{len(rows)} images -> {a.output}; startup {sum(e['startup_s'] for e in report['startup_events']):.1f} s; {n} not completed")


if __name__ == "__main__":
    main()
