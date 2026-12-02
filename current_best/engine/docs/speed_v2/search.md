# speed_v2 / search: coarse search versions (digest P5, levers R6 + R3 = V-A)

Code: `nadirx/search_v2.py` (new, nothing existing edited). Test: `tests/check_search_v2.py` ("search_v2 ok"). Bench: `bench/v2_search.py`.
Drift tool: `tools/v2/warp_drift.py`. Backend option: `coarse/rankers/tokcorr_v2.py` `MapFFTv2` (`fft_impl="planar"` etc., default `"bmm"` = `MapFFT`).

## Entry points (same contracts as `nadirx/coarse.py`)

    at_level_v2(loc, f, scene, st, px, py, err_cfg, level, impl="orig"|"exact", **opts)            -> dict as _at_level
    search_stoppable_v2(loc, f, scene, st, px, py, err_cfg, level, remaining, margin=0.3, impl=..., **opts) -> dict as _search_stoppable

Switching on (lead's job, not done here): in `Coarse.locate` call `at_level_v2(..., impl=cfg["search_impl"], reuse_out=True)` for the swept level and keep
`r["_reuse"]`; in `Coarse.search86` call `search_stoppable_v2(..., impl=cfg["search_impl"], reuse=<that _reuse>)`. `impl="orig"` calls the old functions.
The L-1 reported-only locator (`search="off"`) and `polarity_from != "all"` are passed through to the old code (nothing to fuse).

## Versions

| impl | exact? | what |
|---|---|---|
| orig | exact | the existing functions (baseline) |
| exact (V-A) | EXACT (up to float rounding; fallback also identical when it completes) | below |
| warp (V-B) | CHANGES | NOT BUILT: drift table below fails the gate. `token_grid` / `warp_tokens` (tested geometry) are kept |
| prefix (V-C), cheap86 (V-D) | CHANGES | NOT BUILT (scope cut) |

### exact: what it does
Per level (R6 items 1-5):
1. The reported version joins the 17 sweep versions: all 18 are embedded in one `_embed` (one DINO call per canvas size: 3 calls of 6, was 4).
2. Passes over the map spectra are full: 18 versions -> 2 passes of 9 (`group` = corr_batch, raised by one when that saves a pass; was 1 + 8 + 8 + 1 = 4 passes).
   The tile layout is fixed first with the reported kernel (`_prepare(n_rep - 1)`), so it is today's layout.
3. One mask correlation per canvas (polarity pairs share it): 9 mask versions, was 18. Mask sums are the same integers, so `den` is unchanged.
4. Ties: versions are offered with their position in today's key order; the winner is the first maximum in that order, exactly `hyp()`'s rule.
5. If the winner is the reported version, its answer is reused instead of a second `answer()` on the same tensors (same function, same inputs).
Not done: R6 item 6 (fp64 batched z): it changes rounding, so it is not "exact".
Fallback (R3):
1. `reuse=` takes the main sweep's z of every version (and the tensors of the reported and best ones) on the SAME crop: 18 of 86 versions are not recomputed.
   (`search86` builds the same crop as `locate`; do not pass `reuse` from another crop / level.)
2. DINO batches are per canvas size (per scale), full batches of 8; correlation passes are full (buffer of embedded versions, flushed at `group`).
3. Order = likely headings first (`order="prior"`: |dyaw|/10 + |ln dscale|/ln 1.07); `order="grid"` keeps today's. Clock checked before each DINO chunk; on stop
   the embedded versions are scored and the best so far is returned. Final choice = largest z, ties by today's grid position, so a completed search returns today's answer.
4. With a clock stop the answer can differ from today's by construction (different versions done); with `reuse` it can only be better informed.
If the best version is a reused one without held tensors, it is recomputed once (1 image + 1 pass).

## Test results (CPU, fake net, 171 x 171 token map, 100 m frames with 10 deg yaw error)
Exact vs orig: identical `reported`, `searched` lists, z (1e-4 rel), `hyp`, `n_hyp`, `n_versions` on 3 photos (incl. an inverted one and a no-error run where the reported
version wins); the fallback: orig / exact / exact+reuse / grid-order identical (spots, z, hyp, first_pass, n_hyp) on 2 photos; a clock stop returns a valid partial answer;
`fft_impl="planar"` gives the same top-5 and hyp. Warp geometry (test G): canvas_of(dyaw, dscale) vs the resampled reported canvas, mean abs diff < 0.5 grey level, flipped sign 20+.

Counts per photo (`python -m bench.v2_search --tiny`; same counts at any size):

| stage | version | DINO images | DINO calls | corr passes | mask passes / versions | map spectrum read (tiny) |
|---|---|---|---|---|---|---|
| level, 18-version sweep | orig | 18 | 4 | 4 | 4 / 18 | 67.6 MB |
| | exact | 18 | 3 | 2 | 2 / 9 | 33.8 MB |
| fallback, 86 versions | orig | 86 | 42 | 12 | 12 / 86 | 202.9 MB |
| | exact | 86 | 13 | 10 | 10 / 43 | 169.1 MB |
| | exact + reuse | 68 | 10 | 8 | 8 / 34 | 135.3 MB |

Orin estimate (not measured): the cached map spectrum is ~2.2 GB at 100 m, so level: -2 passes = -4.4 GB = ~-45 ms of traffic at 102 GB/s, plus 1 DINO call and 9 mask
correlations; fallback: 42 -> 10 DINO calls (launch-bound on 4 slow cores), 12 -> 8 passes (-8.8 GB, ~-90 ms), -18 DINO images (~-20 %), and the likely headings come first
under the clock. At altitude (small correlation) the gain is mostly the DINO calls. GPU timing is NOT measured (no GPU).

## Warp drift (T1, run once on CPU: 20 real d1 photos, DINOv2-B + maplora, facet v9, fixed PCA 128, batch 1, RSS 1.0 GB, 91 s)
Cosine between the warped reported token map and real DINO tokens of canvas_of(dyaw, dscale), per cell over the target's valid cells, centred as the search does
(the map mean is replaced by the mean token of the 20 reported canvases). Camera fx 154.5 assumed (d1 has no metadata CSV; altitude from the frame log), yaw 0.

| offset | mean | p10 | worst photo mean | strict mean | raw mean |
|---|---|---|---|---|---|
| +-5 deg | 0.769 | 0.629 | 0.721 | 0.772 | 0.794 |
| +-10 deg | 0.747 | 0.605 | 0.710 | 0.754 | 0.775 |
| +-20 deg | 0.682 | 0.538 | 0.651 | 0.689 | 0.716 |
| +-30 deg | 0.618 | 0.468 | 0.579 | 0.625 | 0.659 |
| x0.87 | 0.800 | 0.672 | 0.742 | 0.799 | 0.822 |
| x0.93 | 0.787 | 0.646 | 0.735 | 0.785 | 0.810 |
| x1.07 | 0.787 | 0.645 | 0.750 | 0.787 | 0.810 |
| x1.15 | 0.787 | 0.638 | 0.746 | 0.785 | 0.810 |
| 10 deg + x1.07 | 0.744 | 0.600 | 0.704 | 0.750 | 0.772 |
| baseline: real canvas shifted 7 px (half a token) | 0.691 | 0.422 | 0.625 | 0.691 | 0.720 |

Reading: the drift is already 0.77 at 5 deg and 0.75 at 10 deg, so by the gate in the brief (mean >= 0.9 at 10 deg) the warp is NOT built. Note the half-token baseline is
lower (0.69, p10 0.42), i.e. the warp error at 10 deg is smaller than the mismatch the correlation already tolerates; so a real-data selection test (T2: is today's winner in the
warp's top-k, k = 2-3, with the real re-score) could still pass, but that needs the pipeline and is not done. Raw ~ centred: centring does not hide the drift.

## Not built / unverified
- warp (V-B), prefix (V-C), cheap86 (V-D): not built. Bytes/FLOP estimates are in `claude_work/speed_v2/papers/P5_search_accel.md`.
- GPU behaviour: DINO output can depend on batch composition at float level on cuDNN/cublas (batch of 6 vs 1), so "identical lists" holds on CPU here; on GPU expect identical
  except near-tied peaks. Needs one A/B on d1 (`bench/ab_report.py`) before default-on.
- `fft_impl` other than "bmm" (half etc.) changes results at rounding level; only "planar" was run (CPU).
- Peak memory: group 9 holds one more version's kernel spectra (+~34 MB at 100 m); the fallback holds only the best and reported score maps.
- Real-size timing, real-store runs: not run. `bench.v2_search.rows(..., sizes="real")` raises; use `tests.check_search_v2.counting` on the pipeline's own call.
