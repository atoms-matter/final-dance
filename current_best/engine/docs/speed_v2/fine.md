# speed_v2: the fine stage (fewer windows, less work per window)

Files: `nadirx/fine_v2.py` (matcher + match_candidate, installed on a FineChain after `nadirx/fine_speed.install`), `tools/v2/replay_fine.py` (log replay),
`tests/check_fine_v2.py`, `bench/v2_fine.py`. Nothing existing is edited. Source of the levers: `papers/P3_matcher_accel.md` (A1-A6, B1, B2, B5, B7).
The LoFTR kernel versions (fused attention / layer / fine matching) are the separate `loftr` package (docs/speed_v2/loftr.md) and combine with these: the
v2 matcher calls `model.loftr_coarse` layers and `model.fine_matching`, so patches from `nadirx/loftr_v2.install` are picked up.

## How to switch on
```python
from nadirx import fine_v2
fine_v2.install(chain, {"fine_v2": "exact"})      # or "order", "cut", "slack", "crop_trunk", "schedule", or a dict of options (PRESETS)
```
Default (`orig`) installs nothing. It turns itself off when the chain uses a batched / compiled / TensorRT matcher. A pipeline hook (`fine_v2` in
`nadirx/config.py`, call after `FS.install`) is for the lead to add.

## Versions (`fine_v2.VERSIONS`)
| version | kind | what |
|---|---|---|
| `orig` | exact | nothing |
| `exact` | exact (float order) | `lazy_fpn` + `sparse_head` + `q_cache` + `skip="strict"` |
| `order` | changes | exact + windows ordered by footprint coverage |
| `cut` | changes | exact + candidate cut after a centre probe window |
| `slack` | changes | exact + layout slack (64 x 48 px) |
| `crop_trunk` | changes | exact + CNN trunk once per crop, windows snapped to multiples of 8 px |
| `schedule` | changes | exact + order + cut |

### Exact tier (same windows, fits, answers whenever the clock does not bind)
* **lazy_fpn (B1).** The CNN is split into trunk (conv1..layer3, the 1/8 coarse map) and the FPN branch that only feeds fine refinement. The branch runs after coarse
  matching. Test: trunk + dense FPN equals `model.backbone` with `torch.equal`.
* **sparse_head (B2).** `layer1_outconv2` (26 % of the CNN, 44 GMAC) is evaluated only at the 9 x 9 neighbourhoods of the matched coarse cells (valid convs): 22.6 MMAC per
  match against 44 GMAC dense, ~20 ms saved at M = 500 and break-even near M = 1900; dense path above `sparse_max_m` = 1500. Exact because `border_rm = 2` keeps every patch
  inside the map, so no zero padding is involved (checked: a patch leaving the map returns None and the dense path runs). Test: relative difference 3e-6 to the dense
  unfold + gather (float order of a different conv shape).
* **q_cache (B5 + the query half of B7).** Per query canvas (shared by every window and candidate) the matcher caches layer-0 self-attention output of the query tokens
  (1/16 of the coarse transformer, ~2 ms per window) and the query's unfolded 5 x 5 fine windows (the original re-unfolds 128 x 25 x 4800 values per window).
* **skip="strict" (A4).** A window with M coarse matches cannot change the candidate when `M <= max(best inliers so far, 3)`: RANSAC inliers <= M, fewer than 4 matches gives
  NO_MATCH (inliers 0), and only a strictly larger count replaces the best. Its fine stage, FPN and RANSAC are skipped (`skip_window`). Tested against the real `me.fit` with a
  fake matcher whose per-window match counts include 0..3 and ties: identical best fit, `nwin`, early exit (162 windows skipped in the test). Frequency on real data is unknown
  (M is not in the logs); `skip="floor"` with `skip_floor = n` (e.g. 9) skips more but changes the logged inliers of hopeless candidates: CHANGES (decision-exact if n < 10,
  the lowest gate).
Fallbacks to the original code: `policy != "grid"` (centre stage), `pool` RANSAC, `match_dump`, `LOG_WINDOWS`, a batched matcher, TRT coarse, canvases the cached path does not
take.

### Result-changing tier (CHANGES RESULTS: needs an A/B on real data)
* **order (A2).** Windows sorted by overlap with the predicted footprint (query box centred on the crop). Same window set, so the best inliers and `nwin` are unchanged
  except at an early exit. On 2 x 2 layouts a centred footprint overlaps all windows equally (ties keep grid order) - 72 % of candidates (off arm) / 60 % (on arm) have 4 windows,
  so it changes little by itself; it is the enabler for `cut`.
* **cut (A1).** After `k` windows (probe), stop the candidate if best inliers < `tau_inl` and max M < `tau_m`. Probe `"grid"`: the first (best-ordered) window, no extra
  window; probe `"centre"`: one extra centre window (+1 window, counted in the replay) so the probe sees the footprint. Thresholds must be calibrated on per-window dumps
  (`match_dump`) so that no candidate that finishes >= 12 (verify) / >= 27 (accept) inliers is cut: not possible from the logs here.
* **slack (A6).** `k = ceil((n - s) / win)` windows over `[s/2, n - s/2]`: a crop of 700 px needs one window instead of two (drops 32 px at each crop edge). Needs the crop-size
  histogram (not logged) to estimate the saving.
* **crop_trunk (A5).** The trunk runs once per crop; windows (starts snapped down to multiples of 8) take slices of its 1/8, 1/4, 1/2 maps; the FPN stays per window. The border
  effect is measured in `tests/check_fine_v2.py` (random weights, BN at identity, so only the trend counts): the coarse-feature error relative to the mean feature magnitude falls
  with the distance from an interior window edge from ~5 at the edge cell to 0.04 at 5 cells (40 px) in; it does NOT stop at the 2-cell border LoFTR cuts, so values of all tokens
  move. Real weights may differ; needs the A/B before use. A5 is not part of `schedule`.
Not built: A7 (per-window deadline check: the engine's `remaining` clock is not reachable from `match_candidate` without editing ir_engine), B3/B4 (INT8 / DLA), B9
(query token compaction), B8 (needs a kernel change in fused_match), C1 (verifyz package).

## Replay on the Orin-emulation log (tools/v2/replay_fine.py)
`python tools/v2/replay_fine.py --csv orin_sim_calls.csv --frames orin_sim_frames.csv`. The log has per call only the windows run and the best inliers. Frames of 27 s or more
(7.8 % / 6.2 % of frames, 17.8 % / 16.1 % of windows) are deadline-bound: saved windows there buy deeper ranks, not time, so seconds are quoted for the other frames.

| arm | windows/frame | s/window | candidates ending < 10 inliers (calls / windows / time) | calls with 4 windows | early-exit calls (>= 60) |
|---|---|---|---|---|---|
| off | 38.3 | 0.234 | 69 % / 71.9 % / 71.5 % | 72 % | 10.6 % (2.2 windows) |
| on | 56.4 | 0.152 | 79.6 % / 79.3 % / 78.5 % | 60 % | 6.2 % (2.2 windows) |
(The digest's 76 % pooled over both arms.)

* **A3 `early_stop_inl`** (replay; top-5 = first 5 calls of a frame, accept gate assumed passed = upper bound): threshold 60 / 100 / 150 saves 5.1 / 3.4 / 2.2 windows per frame
  in both arms, i.e. 0.80 / 0.53 / 0.35 s per frame (on arm), 1.23 / 0.81 / 0.54 s (off arm), all in non-bound frames (no bound frame ever has such a hit). Needs only a config value.
* **A1 `cut`** (upper bound / sensitivity: p = share of < 10-inlier candidates the probe already shows empty; first-window probe adds no window, centre probe adds one per
  candidate). On arm: 14.6 hopeless candidates per frame, 44.7 windows per frame in them, 1.8 candidates per frame with >= 27 inliers.
  | p | grid probe: windows saved / frame (share) | seconds / frame, non-bound frames | centre probe: net windows / frame (share) |
  |---|---|---|---|
  | 0.5 | 15.1 (26.7 %) | 1.85 | 4.0 (7.1 %) |
  | 0.7 | 21.1 (37.4 %) | 2.60 | 12.9 (22.9 %) |
  | 0.9 | 27.1 (48.0 %) | 3.34 | 21.9 (38.8 %) |
  The centre probe breaks even at p = 0.41 (on arm; 0.39 off arm). Each 1 % of candidates ending >= 27 inliers wrongly cut costs 1.8 x 0.01 x 100 = 1.8 lost accepts per 100
  frames (3.5 at 2 %, 8.8 at 5 % in the off arm's 1.76 per frame). The table is a ceiling: p is unmeasured.
* **A2** no replay possible beyond the counts above (changes only which window exits early: ~1 window on 6-11 % of candidates, < 2 % of windows).
* **A4, A6, B-tier**: not replayable (M, crop size, per-window time are not logged).
Time saved by the exact tier per window (estimates, not measured): sparse head ~20 ms at M = 500 and lazy FPN ~41 ms for each skipped window; query cache ~2-3 ms + the query unfold
(~61 MB write per window at fp32); on a 150 ms window about 15-25 ms (10-17 %) when M is ~500, plus whatever A4 finds.

## Benchmark and tests
`python -m bench.v2_fine --json out.json` on a GPU (real 640 x 480 windows, fp16 autocast, random weights): per-window rows (baseline, lazy_fpn, + sparse_head, + q_cache, a skipped window) and
per-candidate rows for every preset (windows run, ms, best inliers, same answer). `--tiny` on the CPU only runs the code path. `python tests/check_fine_v2.py` -> "fine_v2 ok".
`python bench/v2_loftr.py --tiny` ran end to end; it failed first because running a file inside `bench/` makes `bench/profile.py` shadow the stdlib `profile` that torch imports - fixed by
removing the script directory from `sys.path` in `bench/v2_loftr.py` / `bench/v2_fine.py`; an attention row also ran the original path because `LinearAttention()` was left in training mode
(fixed, `.eval()`).

## Unverified
CUDA graphs of the split trunk (written, not run), fp16 autocast accuracy, any timing, the crop_trunk border effect with real weights, real M / skip frequency, real window-1
inlier statistics for `cut`, interaction with `fine_ransac_thread` (the v2 match_candidate replaces it; that option showed no gain at Orin size) and with the match cache of nadirx/fine.py
(it wraps the proxy installed here).
