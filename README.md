# Nadir

> **End-term best (1 Dec 2026):** `current_best/engine/tools/param/arms/endterm_best.json` = our current best (pose layer + matcher adapter below 1 km + per-frame reset) + the abstention preset + coarse adapter W. **W is on but did not pass its test** (dev2 + d1 pooled +0.0057 [-0.0038, +0.0188]); `endterm_best_w_off.json` is the same without it. **The abstention preset failed its test too** (pooled −0.0039 [−0.0103, +0.0029]). It is about neutral on accuracy; most of that loss is frames that miss the 27 s deadline, because it makes the fine stage 1.6–1.8× slower (dev2 median 4.8 → 7.5 s per frame on an L4). `endterm_ours_no_abstention.json` (neither addition) scores the same as `endterm_best.json` (pooled difference +0.0018 [−0.0087, +0.0149]) and is faster. Results on d1 and dev2, contents and caveats: `current_best/ENDTERM_BEST.md`.

Geo-localisation of a downward-looking UAV image against a satellite map: given a thermal (IR) image and optionally a rough position, return the UAV's latitude and longitude. The pipeline retrieves candidate 256 m map tiles, matches the image against 600 m crops around the best ones (MINIMA-LoFTR), fits a homography and converts it to a position. Current best (frozen midterm submission, d1 0.8632): `BEST_RESULT.md`; every other result and what produced it: `docs/RESULTS_HISTORY.md`.

## Setup

Python 3.12 and an NVIDIA GPU. `uv venv .venv && uv pip install -r requirements.txt` gives the pinned environment (numpy 2.5.2, torch 2.11 + CUDA 13; other versions do not reproduce the saved retrieval lists). MINIMA is cloned outside the repo (<https://github.com/LSXI7/MINIMA>, with `weights/minima_loftr.ckpt`); point `MINIMA_REPO` at it (default `~/MINIMA`). The data is not in git: put the Thermal-UAV dataset under `data/raw/thermal_uav` (layout in `scripts/setup_ir.sh`), then build the queries and the offline map index once: `bash scripts/setup_ir.sh`, `bash scripts/build_small_tiles.sh`, `python scripts/retrieve_shared_vlad.py` (arguments in each script docstring), `python scripts/build_ir_index.py --out data/ir_reference`.

## Run

```bash
./run --reference data/ir_reference --input DIR --output out.csv [--no-prior] [--budget 28]
```

`DIR/queries.json` is a list of rows (`name`, `image`, `camera`, `attitude_deg`, `height_takeoff_m`, `height_agl_m`, and optionally `prior_lat` / `prior_lon`; `scripts/make_e2e_manifest.py` builds one from the dev queries). The output is one CSV row per image in the listed order (`name,status,latitude,longitude,confidence`; the schema lives in `to_row` in `nadir/deadline_runner.py`), plus `out.csv.timing.json` with the startup time and per-image seconds and debug. Every image gets one hard budget (28 s by default); an image over it is a no-match row. A stopped run resumes from `out.csv.partial`. Settings are in `nadir/ir_default.py`. `scripts/run_e2e_all.sh` runs the four dev evaluations (small / held-out, with / without a prior).

## Score

```bash
python scripts/score_run_output.py --input DIR --output out.csv      # one run
python scripts/score_e2e_full.py                                     # the four runs of run_e2e_all.sh and the pooled score
python scripts/score_official.py report --prefix gflat                # re-score saved batch-pipeline matches (no GPU)
```

The scorer is `nadir/scoring.py`: sigma = sqrt(8^2 + (3 GSD)^2) from the native focal length and take-off height; error within 1 / 2 / 4 / 8 sigma = +10 / +6 / +3 / 0, beyond 8 sigma -20, no match 0; accuracy = points / (10 x images). Error is the WGS84 geodesic distance. `python -m unittest discover -s tests` runs the tests.

## EO baseline

The repo started as a benchmark on UAV-VisLoc (EO): `scripts/build_tiles.py`, `scripts/retrieve.py` (MegaLoc + VLAD), `scripts/match_edm.py`, `scripts/evaluate.py`, with the 360 queries in `benchmark_data/queries.json` (the images in `benchmark_data/queries/` are not in git: `python scripts/build_queries_visloc.py` regenerates them from the dataset); formats are checked by `nadir/io.py` and `scripts/validate_outputs.py`. It is not part of `./run`.
