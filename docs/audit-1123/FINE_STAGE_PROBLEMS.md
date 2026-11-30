# Fine stage: every structural problem found so far (14 Nov 2026)

Status per item: MEASURED (benchmark numbers), CODE (read in the code, effect not measured), SUSPECTED (plausible, needs a test).
Code: `fine_bs/scripts/match_minima.py` (match_candidate, center_view), `fine_bs/scripts/match_edm.py` (views, starts, paste, fit), `fine_bs/nadir/ir_engine.py` (crop, thr_of, stages), `nadirx/fine_speed.py`.

Example used throughout: 300 m, f = 200 px, 320 x 256 frame -> 1.0 m/px matching gsd, query 480 x 384 px (611 x 611 at heading 45), map crop 1200 x 1200 px, LoFTR input 640 x 480.

## A. Query preparation

| # | Problem | Why it hurts | Status | Fix |
|---|---|---|---|---|
| A1 | Query cropped to 640 x 480 when its rotated box is larger | frame content thrown away: up to 5 % at native/1.5, up to 25 % when rendered larger | CODE (areas computed) | `match_canvas = "fit"` (exists, off; PyTorch backbone only) |
| A2 | Fill regions are matched: black rotation corners (rectification borderValue 0) and median-grey padding are part of the query canvas, and no mask is applied (`fit(..., mask=None)`, `coarse_matching(mask_c0=None)`) | brute force keeps every mutual NN, including cells in fill: pure outliers, and the black/grey borders are artificial edges. Pair-level tests masked them (valid0); the pipeline does not, so the two disagree | CODE; effect SUSPECTED | pass the valid mask to the fit (the `mask` argument exists) or to coarse matching |

## B. Windows

| # | Problem | Why it hurts | Status | Fix |
|---|---|---|---|---|
| B1 | Windows are a fixed grid (1200 px crop -> x at 0 / 560, y at 0 / 360 / 720), not placed where the frame probably is | the team noted it: the crop centre lies only 40 px inside either column (center_view docstring) | CODE | first window centred on the predicted spot; overlaps >= footprint |
| B2 | The footprint (480 x 384) is bigger than the overlaps (80 / 120 px), so it usually straddles 2-4 windows | each window matches only its part of the frame: the truth's inliers are split | CODE | agreement sum, pooling, re-centre (C3) |
| B3 | Partial overlap confuses LoFTR itself: in a window that holds 40 % of the footprint, 60 % of the query has no counterpart; cross-attention and dual softmax spread over wrong cells | more spurious matches, fewer right ones than the overlap share alone predicts | SUSPECTED | re-centre so the window holds the whole footprint |
| B4 | Best window takes all: windows are never combined | split truth (e.g. 90 + 60) loses to a look-alike that fits wholly in one window | CODE | agreement sum / pooling |
| B5 | Agreement below the bar is lost: two windows placing the frame at the same spot with 70 + 70 inliers (bar 106) give no answer | right frames rejected at this stage | CODE | agreement sum / pooling |
| B6 | Early exit in raster order: the first window over `early_exit` stops the scan, even if the truth sits in a later window | a look-alike in window 1 with 240-340 inliers (seen at YoloCA) can end the search before the true window is matched | CODE; size SUSPECTED | early exit only after all windows of the crop, or on agreement |
| B7 | Position from a partial window: when only part of the footprint is in the window, H is fitted on that part and the camera centre is extrapolated outside the matched area | small fitting errors grow with extrapolation: +6 instead of +10 | SUSPECTED (fits the 1-2 sigma scatter) | re-centre and refit |
| B8 | Compute: each window re-runs the transformer on the full query canvas | time | CODE | (query CNN features are already cached) |

## C. Fit and accept

| # | Problem | Why it hurts | Status | Fix |
|---|---|---|---|---|
| C1 | Confidence cut-off 0.2 discards right matches on repetitive ground (55 % for s250) | fewer inliers for the truth | MEASURED | brute force (adopted in the candidate config) |
| C2 | 8-DOF homography per window although the truth is close to a 4-DOF similarity | extra freedom fits wrong match sets, worse positions | MEASURED at pair level | similarity fit (pipeline run queued) |
| C3 | RANSAC finds self-consistent wrong sets on periodic ground (aliasing): 100-340 inliers | the confident -20 answers | MEASURED | higher bar (x1.30 works), relational accept |
| C4 | Hard tolerance (3 / 8 px): counts and every threshold depend on it | thresholds are not transferable between settings | MEASURED | re-tune per setting; MAGSAC as second opinion |
| C5 | Inlier count mixes correctness with overlap size and texture | thresholds differ by altitude / dataset; split truth looks weak | MEASURED (per-band impostor levels) | normalise by matched area, or combine windows |
| C6 | Thresholds were set by scaling, then x1.30 by a pipeline sweep; any change in A-B changes the count scale | every fix above needs its own threshold sweep | MEASURED | sweep in the full pipeline, choose on HyTES held-out |

## D. Candidates and stages

| # | Problem | Why it hurts | Status | Fix |
|---|---|---|---|---|
| D1 | Candidate crops (top 5) overlap each other; the same placement found in two candidates is not combined either | same as B4 one level up | CODE | agreement across candidates |
| D2 | Candidates compete by maximum inliers only; no comparison of "best here" vs "best elsewhere" | the aliasing signature is relational; never used | CODE | accept classifier on all candidates (data: queued candidate-logging run) |
| D3 | Offline estimates of threshold changes are wrong in both directions (later stages rescue rejected frames) | misleading decisions | MEASURED | decide thresholds in the pipeline only |

## E. Position

| # | Problem | Why it hurts | Status | Fix |
|---|---|---|---|---|
| E1 | d1 camera points ~1.2 deg sideways (body frame) | ~6 m at 300 m: +6 instead of +10 | MEASURED (held-out within 1 sigma 0.84 -> 0.92) | calibration, team decision |
| E2 | d1 heights ~6 % below what the fits imply | wrong render scale, ray error | MEASURED (+0.013 on d1, slightly negative elsewhere) | calibration, team decision |

## F. Training

| # | Problem | Why it hurts | Status | Fix |
|---|---|---|---|---|
| F1 | Loss trains the dual-softmax confidence; brute force uses mutual NNs of raw features | the trained quantity is not the one used | MEASURED (fine-tuning gains vanish in the pipeline) | feature loss F1 / F2 (queued) |
| F2 | Fine-tuning raises the inliers of wrong placements as much as of right ones | thresholds rise, gain vanishes | MEASURED | objective, data mix |
| F3 | Short, narrow runs: ~3,600 HyTES positives once, backbone frozen, one source | little room to learn thermal-vs-map | MEASURED (plateau by step 500-1000) | 94.5 k rebuild, more 150-500 m real thermal, backbone last stage |

## G. Measurement

| # | Problem | Why it hurts | Status | Fix |
|---|---|---|---|---|
| G1 | HyTES truth not corrected for per-line offsets (up to 81 m) | HyTES absolute scores capped; noisy choice set | MEASURED | correct per line before scoring |
| G2 | Pair-level "points" count 2-8 sigma as -20 (contest: +3 / 0) | pair-level rankings slightly off | CODE | one-line fix in r11_report.py |
| G3 | Oracle pooled threshold dominated by HyTES impostors | absolute oracle levels low for every matcher | MEASURED | compare matchers only, not levels |
| G4 | Sharing GPUs between a pipeline run and another job lost workers (x1.15 run) | incomplete results | MEASURED | never share pipeline GPUs |

## Order of tests (full pipeline, each with its own threshold sweep, chosen on HyTES held-out)

1. A2 mask the fill (cheap, removes noise; may shift counts).
2. Re-centre on the best window's placement (B2, B3, B7) at the current bars, then swept.
3. Agreement sum across windows and candidates (B4, B5, D1).
4. Early exit only after the whole crop (B6).
5. Pooled RANSAC (B4, B5) with its own pool threshold.
6. Fit canvas (A1).
7. Accept classifier on all candidates (D2) once the candidate-logging run exists.
