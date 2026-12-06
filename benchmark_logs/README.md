# Benchmark logs: main `9cd7c2d`

These are the raw outputs behind `CLEAN_MAIN_BENCHMARK.md`. They were run on PARAM (A100) through the production `run serve` path on 5–6 Dec 2026.

| Folder | What | PARAM jobs | Frames |
|---|---|---|---|
| `main_9cd7c2d/full19_normal` | d1, dev2, P4, Thermal-UAV test and 15 HyTES cases; normal frames, search prior within 5 km | 818455–818460 | 4,668 |
| `main_9cd7c2d/new_sets_and_displaced_search` | `pos__main__*`: 5 HyTES DEM-test sites, FerraraIT and VintageDairy (stores built fresh); `neg__main__*` / `neg__s250__*`: displaced search (centre 5.5–7.5 km off), main vs main without `s250_high` | 818532, 818533 | 2,336 |
| `main_9cd7c2d/pose_layer_onoff` | `full__*` / `imu__*` / `nodem__*`: full pipeline, image-tilt blend off, DEM off; same frames | 818516 | 4,795 (a few Thermal-UAV and De Hoop shards were cut at the job end) |

Each folder holds:

- `results/<case>/<shard>.jsonl`: one row per frame.
  - `key`: the frame filename.
  - `result`: the serve `RESULT` line (`RESULT, key, match|no_match, lat, lon, conf`).
  - `seconds`: from sending the row to receiving the result.
  - `error`: WGS84 error in metres.
  - `points`: contest points; 0 if later than 30 s.
- `serve_logs/<case>.log.gz`: stderr of each serve process. It has start-up checks (matcher checkpoints with sha256, DEM, kernels) and one debug line per frame, cut at 2,000 characters. The debug line holds the coarse rank-1 position, sweep z, ranked spots, the spots given to the fine stage, and the final answer with its reason.
- `cases/<case>/`: `case.json` (metadata path, synthetic flag, `negative` flag for displaced search), `config.json` (the exact serve config) and `keys` (the frames sent).
- The harness and scoring scripts: `bench.py`, the sbatch files, `build_*.py`, `score_*.py`, `retrieval.py` and `full19_tables.py`.

**Path note:** paths inside the configs and logs point to PARAM (`/scratch/yashm.iitp/...`). Ground truth is not in these files; it is in each case's metadata CSV on PARAM.
