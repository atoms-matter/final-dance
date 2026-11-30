# Fine matcher: where it loses points and what to change

13 Nov 2026. Scope: the fine stage only. That covers query rendering, crops and windows, MINIMA-LoFTR (s250), RANSAC, the accept rules, the fallback stages and the position from the homography.

Method: I read the code (`nadirx/fine.py`, `nadirx/fine_speed.py`, `fine_bs/nadir/ir_engine.py`, `fine_bs/scripts/match_minima.py`, `match_edm.py`, `container/config/mvp.json`). I also analysed the per-candidate logs of the merged pipeline on all 1659 frames: `report-history-2026-11-10/param_copy/full_v/eval/results/merged/*_exact.jsonl`, with d1 truth from `~/Downloads/d1/images/metadata.csv`. No new GPU runs were made for this report. The window-coverage figures come from the engine's own functions, run on the CPU on d1 metadata. The script is `fine_logs_analysis.py`.

"True place" means the coarse rank-1 spot is within 128 m of the truth (`coarse_r1_err_m`). "False" means it is more than 500 m away.

## 1. What the fine stage does today

The query is rectified with yaw, pitch and roll to north-up. It is rendered at the matching gsd: native / 1.5, or native under 150 m, clipped to 0.5 to 8 m/px.

For each candidate spot, a square crop of min(600 m, 256 m + query footprint) is cut. The crop is tiled into fixed 640 x 480 windows by `match_edm.starts` (the fewest windows that cover it). The query is pasted at the centre of a 640 x 480 canvas, padded with its median grey. LoFTR runs on each window, and each window gets its own RANSAC (8-DOF homography, 3 px threshold, unweighted). The best window by inlier count wins, and the stage stops once a window reaches 60 inliers.

The accept rule is an absolute inlier count: 27 for ranks 1 to 5, 35 for later stages. After that come the rotation gate, two-pass, the gsd retry, fallback ranks 6 to 30, the centre window, verify-accept and the coarse last answer. The position is the camera foot: the ground point under the image centre from H, minus the ray offset from the metadata attitude.

## 2. Where it lags (evidence)

### 2.1 The window layout loses about 40 % of the co-visible area in the most common case

The crop is centred on the candidate spot. When retrieval is right, the true footprint therefore sits at the crop centre. The fixed 640 x 480 grid puts a seam close to that centre: the code's own `center_view` docstring says so. The canvas is also smaller than the rendered query from about 200 m up.

Share of a centred footprint that the best grid window sees (engine functions on d1 metadata):

| alt | matching gsd | rendered query (px) | crop (px) | best window covers (x by y) |
|---|---|---|---|---|
| 100 m | 0.50 | 384 x 343 | 897 | 1.00 x 0.58 |
| 150 m | 0.75 | 407 x 406 | 749 | 1.00 x 0.76 |
| 200 m | 0.67 | 610 x 610 (cut to 480 rows on the canvas) | 993 | 0.74 x 0.79 |
| 300 m | 1.00 | 510 x 573 | 829 | 0.89 x 0.63 |

Typically only 55 to 60 % of the true footprint is co-visible in the window that decides the candidate. Every stage that fixes this geometry rescues frames:

- **Two-pass** re-crops 1.5x the footprint around a near miss, so a single window holds all of it. It ran on 166 frames and was accepted on 31. **30 of the 31 scored +10, 1 scored +6.** Under 150 m it rescued 27 of 89.
- **gsd retry x1.5** shrinks the query so it fits a window. It gave **67 answers**, the largest rescue stage.
- **Pooled RANSAC** merges matches across windows. On CartoSat A it scored +0.028 with 13 gains; it failed only because of one wrong answer at the absolute threshold of 35.
- The **centre window** is only a late fallback, at threshold 35.

### 2.2 The decision is a raw inlier count, and the count is low exactly where the matcher is weakest

Inliers on the rank-1 crop when it holds the true place, against when it is a false place:

| alt | true: median, share < 27 | false: max, n |
|---|---|---|
| < 150 m | 32, **0.41** | 10, 45 |
| 150 to 350 m | 90, 0.19 | 24, 12 |
| 350 to 1000 m | 78, 0.16 | 10, 42 |
| 1000 to 2000 m | 91, 0.14 | 9, 109 |
| 2000 m + | 216, 0.01 | 19, 28 |

The HN120 impostor ceiling of 26 is what set the threshold of 27.

- Of 260 unanswered frames, about 60 have a gate-passing candidate with 12 to 26 inliers. That is the pool a better decision can draw from.
- Lowering the count is not the fix. The older stack's sweep found "rules adding inliers below 35 add as many impostors as they rescue", and h-scale and h-rotation do not separate true from false.
- What separates them is agreement between independent passes. Two-pass answers are 30 of 31 at +10, and verify-accept answers are 15 of 15 positive.

### 2.3 The rendered scale is wrong by about 7 % on the real camera

The answer homography's local scale (matched height / assumed height):

- d1: 1.026 under 150 m, 1.071 at 150 to 350 m, 1.073 above.
- HN120 (same camera): 1.025 / 1.069 / 1.071.
- Every HyTES and P4 set (rendered with exact metadata): **1.000**.

So this is a property of the real camera or its metadata (fx 200.27, or the altitude reference), not of the matcher. The query is rendered 7 % too small before matching, so LoFTR on its 8 px coarse grid works across a scale mismatch it was not trained for. s250 was trained at exact scale on 100 to 119 m frames.

### 2.4 Position precision falls with altitude, and the error follows the homography's distortion

Points mix of fine answers:

| alt | +10 | +6 | +3 |
|---|---|---|---|
| < 150 m | 0.94 | 0.05 | 0.02 |
| 150 to 350 m | 0.81 | 0.15 | 0.03 |
| 350 to 1000 m | 0.63 | 0.32 | 0.04 |
| 1000 to 2000 m | 0.56 | 0.39 | 0.06 |
| 2000 m + | 0.69 | 0.29 | 0.02 |

On the clean-metadata sets, error per km of altitude correlates (Spearman) with:

- the homography's departure from a similarity: |scale - 1| 0.27 to 0.34, |rotation| 0.13 to 0.50;
- fewer inliers: -0.24 to -0.44.

On d1 and HN120 it correlates with camera tilt (0.29 and 0.33), which points to the attitude and offset model.

The query is already rectified to north-up at a known gsd, so the true mapping is close to a similarity. A free 8-DOF homography fitted on 27 to 60 points absorbs noise into the projective terms, and those terms move the centre point.

Part of the high-altitude loss is the proxy map, not the matcher: the Agulhas reference is 10 m Sentinel-2 pseudo-pan.

### 2.5 Some true-place failures are representation failures, not threshold failures

At 150 to 1000 m, 23 unanswered frames had the true place at rank 1 and the matcher found 0 to 16 inliers (median 4 to 5) on MeteorCrater, YoloCA, ControlledRelease and P4. No threshold or window change rescues a crop with 4 inliers. This needs a better matcher or input normalisation.

Above 1000 m, 132 of 144 unanswered frames are retrieval misses (BrazoriaTX, Agulhas). Fine matching is not the bottleneck there.

### 2.6 Time goes to frames that end unanswered

| frames | fine stage |
|---|---|
| answered | median 1.1 to 1.6 s (A100) |
| unanswered | median 5.6 to 10.3 s, walking about 55 candidates (top 5, regsd, fallback 6 to 30, centre 1 to 20) |

Fallback ranks 6 to 30 and the centre stage produced 10 of 1399 answers. On the Orin that time is either lost or pushes frames to the wall.

(Side note: every CUDA out-of-memory error in the laptop reproduction came from the coarse token ranker, `dino_tokens.correlate`, not from the matcher.)

## 3. Recommended changes, ranked

### 1. Footprint-aware windows (highest value, low risk, cheap)

- Make the first window of every top-5 candidate the one centred on the predicted footprint. It already exists as `center_view`, but only as a late fallback at threshold 35.
- Lay the remaining grid with stride ≤ window - footprint, so any footprint position is wholly inside one window. Order the windows by distance from the centre.
- Size the canvas to the rendered query plus a margin for coarse error. `match_canvas = "fit"` exists but is off because the TensorRT plan is fixed at 640 x 480. Build the plan with a dynamic shape profile, or with two or three fixed sizes.
- Derive all of this from the frame. The contest camera may not be 320 x 256 / fx 200, and the constants (600 m, 640 x 480) are d1-shaped.

Expected effect: more true-place inliers in the first pass, so fewer frames fall into the slow stages and the fine stage gets faster.

Test: replay the same candidates (oracle tile and HN120 impostors), comparing inliers and impostor ceilings before touching thresholds.

### 2. A per-frame scale and rotation re-render pass

When the first accepted or near-miss H says |s - 1| > 3 % or |rot| > 3°:

1. Re-render the query at height x s and yaw + rot.
2. Re-match the single centred window.
3. Keep the refined H.

This is two-pass generalised. It uses only the frame's own evidence, not anything learned across test frames. Cost: one window. It fixes the 7 % scale on the real camera, feeds `height_match` (committed on `research-lead-1112`), and gives the decision layer a second, nearly independent position.

### 3. Decide on agreement and significance, not a count

Make accept a small monotone score over:

- inliers;
- the inlier hull's share of the query;
- the median residual;
- **agreement in metres between the pass-1 and re-render positions**;
- `verify_z`;
- coarse and fine agreement.

Set the cut per altitude band with Learn-then-Test on scenes not used to fit it. Two reasons:

- Changes 1, 2 and 4 all shift the inlier counts, so with a count threshold every improvement needs re-tuning and risks the impostor ceiling (pool35 and MAGSAC both failed this way).
- The about 60 frames with 12 to 26 inliers are reachable only this way.

Guard: keep the impostor sets (HN120 plus retrieval-mined) in every run. The SP+LightGlue agreement accept added wrong answers on pan.

### 4. Constrained geometry and photometric polish for precision

Keep the homography only for the gates. For the position:

1. Fit a 4-DOF similarity, or a 6-DOF affine at most, with confidence-weighted LO-RANSAC (`cv2.USAC_ACCURATE` or MAGSAC with `mconf` ordering).
2. Refine translation, scale and rotation by dense alignment of the warped query on the crop (ECC or CFOG NCC; the CFOG features are already computed in `verify_z`).

This targets the +6 band, which holds 30 to 39 % of answers above 350 m: each move from +6 to +10 is worth 0.4. Test it offline once a run logs the inlier points (`log_match_feats`, `log_inlier_pts`).

### 5. Attitude at altitude: a regularised pose, not "ray or PnP"

One degree of attitude error is 52 m at 3000 m, more than 1 sigma. Instead of choosing between the ray and PnP:

- Combine the metadata attitude as a prior (about 1 to 2°) with the pose implied by the inliers.
- Use the metadata alone when the inliers are poorly spread.

Pure PnP was worse on d1 (20 m against 5 m median) because it is unconstrained at 320 x 256. The question is whether a prior-weighted version wins at altitude.

Test: HyTES or P4 with injected 1 to 2° attitude noise, from the logged inlier points.

### 6. Matcher training aimed at the contest

s250 was trained on frames from 100 to 119 m, with one seed, on the coarse transformer only. It gives 0.59 to 0.87 times stock's inliers and is worse than stock above 160 m. The next round should:

- train across the matching gsds actually used (0.5 to 8 m/px);
- use PAN-like 11-bit references;
- include the fine head (precision);
- train on full-footprint windows (change 1);
- pick checkpoints on the calibrated decision of change 3, not on the count threshold T.

A cheaper interim step: use stock and s250 agreement on one centred window as a verification feature for near misses.

### 7. Restructure the time budget around the decision

Order the stages:

1. top 5 with centred windows
2. re-render / two-pass on the best near miss
3. gsd retry
4. a cheap feature-correlation pre-screen (backbone conv, as in `cons_accept`, a few ms per candidate) that picks which of ranks 6 to 30 earn a LoFTR call

Drop the blind centre sweep, which answered 4 frames. This matters on the Orin, where an unanswered frame currently burns 6 to 10 A100-seconds.

**Not recommended:**

- lowering 27 / 35 on its own;
- swapping to MAGSAC without recalibrating;
- larger crops;
- turning on pooled RANSAC at a count threshold (it rescues, but at a fixed count it lets impostors through).

## 4. What is not established

- Coverage figures assume the footprint is at the crop centre. Real coarse error moves it, sometimes better and sometimes worse.
- The correlations in 2.4 are from proxy sets (HyTES renders, synthetic P4) and are not causal proof. The P4 and Agulhas references limit precision on their own.
- "True place" by rank-1 distance misses true places at ranks 2 to 30, so the counts in 2.2 are lower bounds.
- Everything here is measured on frames at or below 350 m with the real camera, or on renders above that. The final test's camera, 11-bit PAN map and terrain are unseen.
