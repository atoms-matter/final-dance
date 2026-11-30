# Fine stage: how it actually works, what is wrong with it, and what to test (plan only, 14 Nov 2026)

Every statement about code below was read from the benchmark copy `/scratch/yashm.iitp/hif_fine_v1/repo_bench` (= repo_v4 + default-off research switches):
`fine_bs/nadir/ir_engine.py`, `fine_bs/nadir/ir_default.py`, `fine_bs/scripts/match_edm.py`, `fine_bs/scripts/match_minima.py`, `nadirx/fine.py`, `nadirx/fine_speed.py`,
`fine_bs/container/config/mvp.json`, MINIMA `third_party/LoFTR_minima`. Labels: **[code]** read in the code, **[measured]** from our runs, **[estimate]** arithmetic, **[suspect]** untested.

---

## Part A. The two direct questions

### A1. d1 vs d1 5 km

Same 500 frames, same images, same truth, same map. Only the **search prior** differs [measured from the metadata]:

| set | prior centre vs truth | what it simulates |
|---|---|---|
| `hif_d1truth` | 0 m (prior = truth for every frame) | the organiser metadata as given |
| `d1raw` | median 2.6 km, p90 3.9 km, max 4.8 km | a realistic GPS-denied prior |

The coarse search covers a radius of ~5 km around the prior either way, so the difference is where in that radius the truth sits. The fine stage gets different candidates (and in
a different order), not different difficulty. d1raw scoring 0.004 higher is noise. 57 % of d1 frames are below 150 m (median 148.5 m).

### A2. The "bar": what it is and whether it was tuned properly

**What it is** [code]: every candidate's RANSAC inlier count is compared with a threshold that depends on the stage:

| setting | used where | production | s250-bf (x1.0) |
|---|---|---|---|
| accept_thr | top-5 candidates (and gsd retry, dense) | 27 | 106 |
| fallback_accept_thr | ranks 6-50 | 35 | 138 |
| centre_accept_thr | the single centred window, ranks 1-20 | 35 | 138 |
| early_exit | stop scanning a crop's windows once one window reaches it | 60 | 236 |

"x1.30" multiplied these four together.

**Was it tuned properly? No.** Five problems:
1. **Not all inlier-scale settings were scaled.** Brute force produces about 4x more inliers than the shipped matcher, but these stayed at their production values [code]:
   `two_pass_min` 10 (near-miss re-match), `verify_accept` T = 20 and its >= 12 candidate filter (CFOG-verified answers for frames left unanswered), `rot_override` 100
   (large rotation allowed above 100 inliers), `revoke_weak` 60. At brute-force scale these are almost always passed, so the late stages behave differently from production.
2. **One dimension only.** All four were scaled by one factor. accept vs fallback vs early exit were never varied separately.
3. **The choice criterion cannot discriminate.** I said "chosen on HyTES held-out", but its values for x1.15-x1.75 are 0.676-0.684, inside its noise (565 frames). Then I
   recommended x1.30 because it was best on d1. That is choosing on d1. It should not have been presented as a choice.
4. **No noise estimate.** No confidence intervals were computed for any pipeline difference.
5. **The scale itself moves with every change.** Masking, pooling, re-centring or a new checkpoint all change inlier counts, so a bar tuned now is only valid for this exact pipeline.

What proper tuning looks like is in Part E (protocol) and experiment 1.2.

---

## Part B. The pipeline end to end, every decision

### B1. Query preparation [code]
- Read the 16-bit frame, percentile stretch to 8 bit, undistort, rectify north-up with heading = yaw + 180 (the "ps" mount convention).
- **Matching gsd** (`matching_gsd`): native gsd = height / f; matching gsd = native / 1.5, clipped to [0.5, 8] m/px. Frames whose native / 1.5 < 0.5 (height < ~150 m at f = 200,
  i.e. 57 % of d1) use native / 1.0 on a finer 0.3 m map (`low_gsd_fine`). Why 1.5: renders the query 1.5x larger than native so LoFTR's 8 px cells cover less ground (more cells
  on the footprint). Origin: earlier team sweeps; not revisited for brute force.
- d1 at 300 m: native 1.5 m/px -> matching 1.0 m/px -> the 320 x 256 frame becomes ~480 x 384 px; rotated by the heading its bounding box is up to ~611 x 611 px [estimate].

### B2. Candidates from the coarse stage [code]
- The coarse stage returns ranked spots; each becomes a 256 m "tile" centred on the spot. Top-5 are matched first, ranks 6-50 only if nothing is accepted.
- **Crop** (`crop_rule = tile_footprint`): a square of side (256 m + the query's long side in metres), cut from the map at the matching gsd. d1 at 148 m: ~560 m = ~760 px;
  d1 at 300 m: ~870 m = ~870 px [estimate]. (Not 1200 px as the other session assumed.)
- Map crops are grey-converted RGB / PAN; optional stretch / blur / LCN options exist, all off.

### B3. Windows and canvas [code]
- LoFTR always gets two 640 x 480 images (fixed because of the TensorRT plan and CUDA graphs).
- Query canvas: the rendered query pasted at the centre of a 640 x 480 canvas filled with its median grey; **if the rotated query is larger, its edges are cut off** (`paste`).
- Map windows: the crop is covered by the fewest equally spaced 640 x 480 windows (`starts`). For an 870 px crop: x at 0 and 230 (overlap 410 px), **y at 0 and 390
  (overlap only 90 px)** [estimate].
- **Consequence [estimate]:** at ~300 m the footprint (384-611 px tall) is far taller than the 90 px vertical overlap, so the true footprint is split between the two rows of
  windows for most positions; each window can only match the part it contains. At ~150 m (footprint 256-410 px, overlap ~200 px) the split happens mainly at diagonal headings.
  This matches a measured pattern: d1 placements within 1 sigma 0.91-0.94 below 200 m but 0.73-0.78 at 200-400 m [measured]. Correlation, not proof.
- Every window is matched against the same query canvas; the windows of a crop are scanned in fixed order; **early exit** ends the crop at the first window reaching
  `early_exit` inliers [code].

### B4. The matcher (MINIMA-LoFTR, s250 weights) [code]
| part | configuration | note |
|---|---|---|
| backbone | ResNet-FPN, initial 128, blocks 128 / 196 / 256, outputs 1/8 (coarse, 80 x 60) and 1/2 (fine) | frozen in all our training |
| position encoding | 2-D sine, absolute | |
| coarse transformer | 8 layers (self, cross) x 4, d_model 256, 8 heads, **linear attention**, FFN 256 | the only part we trained |
| coarse matching | dual softmax, temperature 0.1, threshold 0.2, **border_rm 2** (cells within 2 of the edge never match), mutual NN | brute force = threshold 0 |
| fine stage | 5 x 5 window at 1/2, 1 self + 1 cross layer, d_model 128, linear attention | skipped in brute force |
| weights | MINIMA (trained on RGB plus modalities synthesised from RGB, incl. infrared) -> s250 (250 steps on real Thermal-UAV 100-119 m) | |
- Brute force (`NADIR_COARSE_ONLY` + loftr_thr 0 + RANSAC 8 px): every mutual nearest neighbour of the dual-softmax matrix, cell positions (no fine refinement).
- **Not masked [code]:** the coarse matching is called with `mask_c0 = mask_c1 = None`, and `fit()` with `mask = None`. The black rotation fill inside the query and the grey canvas
  around it are matched. Matches whose query point falls outside the query image are dropped by `fit()`'s inside check (so the grey border mostly drops out), but **the black
  rotation triangles inside the query image are not**. In brute force every one of those cells produces a mutual NN. Our pair-level tests masked them; the pipeline does not.

### B5. Fit and validity [code]
- `cv2.findHomography` RANSAC (3 px; 8 px for brute force), 8 degrees of freedom, on the window's matches mapped to query / crop pixels.
- Validity gate: homography sane, rotation within 15 deg (the scale test is off by a measured team decision), or up to 30 deg with >= 100 inliers (`rot_override`).
- Score = inlier count. Position = the camera foot through the homography (ray from the image centre, using pose and height).

### B6. Stages [code]
1. **top-5**: all five candidates are matched (no stop across candidates); the valid one with most inliers >= accept_thr wins. Nothing compares it with the runner-up
   (an `ambiguity_rho` refusal exists in the code, off).
2. **two_pass**: if nothing is accepted and some candidate had two_pass_min .. accept_thr - 1 inliers, its crop is re-cut to 1.5x its predicted footprint, centred on its
   homography, and matched again (same accept_thr). This is the "re-centre" idea, already present, but only for near misses.
3. **gsd retry x1.5**: the top-5 again with the query rendered coarser.
4. **fallback**: ranks 6-50 at fallback_accept_thr.
5. **centre**: ranks 1-20 with one centred window, centre_accept_thr.
6. **verify_accept**: a frame still unanswered takes its best candidate with >= 20 inliers that a CFOG photometric check confirms (peak z >= 5, margin >= 1).
7. **last answer / guess**: coarse-only answers (not scored as fine).
- Existing but OFF and never benchmarked by us: `pool_ransac` (one RANSAC over all windows), `match_canvas = fit` (no query cropping, PyTorch only), `dense_windows`
  (more overlapping windows), `ambiguity_rho`, `second_looks` (photometric variants), `early_stop_inl`, `boresight_deg`, `map_shift`, `height_match`, `gsd_scale`.

### B7. Training (what produced L / R11 / F) — details in METRICS_ALL.md
- Labels: stock-LoFTR matches checked against per-line offsets (good), pose + line offset (hard), RoMa (roma). Selection bias: positives are mostly frames LoFTR already matches.
- Pairs: rendered as the pipeline renders, BUT always one window containing (most of) the footprint, the rotation fill masked in evaluation, no window split, no early exit.
  **The training and pair-level evaluation never see the window / crop mechanics that the pipeline imposes.**
- Loss: LoFTR focal on dual-softmax confidence (+ fine); backbone frozen; 1,000-2,000 steps x 12.

---

## Part C. Where we lose, with evidence status

| # | problem | evidence | likely size |
|---|---|---|---|
| 1 | Confident wrong answers on repetitive ground (look-alike crop or period shift wins) | [measured] tuav_test 15 vs 3, YoloCA, P4 | the largest remaining loss outside d1 |
| 2 | True footprint split across windows at >= ~200 m; truth scored on part of its evidence; position extrapolated | [code] + [estimate] + correlation with the d1 200-400 m precision drop | unknown, possibly large at 200-400 m |
| 3 | Inlier-scale settings left unscaled for brute force (two_pass_min, verify T, rot_override, revoke) | [code] | unknown |
| 4 | Rotation fill matched (brute force) | [code] | unknown; pair level masked it |
| 5 | Early exit in fixed window order can end a crop on a look-alike window | [code] | unknown |
| 6 | Query cropped when its rotated box exceeds 640 x 480 (rendered >= ~300 m on d1, tuav camera) | [code] + [estimate]: up to 5 % at native/1.5, up to 25 % when rendered larger | small-moderate |
| 7 | Accept decision uses one candidate's count; no relational evidence (runner-up elsewhere, agreement across windows / candidates / gsds) | [code] | probably the main lever for #1 |
| 8 | d1 camera-mount angle ~1.2 deg and height ~6 % | [measured] | ~+0.03 / +0.01 on d1 |
| 9 | Fine-tuning raises wrong-placement inliers as much as right ones | [measured] | blocks training gains |
| 10 | Training labels from LoFTR itself; validation positives LoFTR-selected | [code] | biases what training can learn |
| 11 | Linear attention in the coarse transformer (an approximation of softmax attention) | [code]; effect [suspect] | unknown |
| 12 | Coarse 1/8 grid, no refinement in brute force | [measured]: sub-cell refinement no gain | small |
| 13 | HyTES truth has uncorrected line offsets | [code / data] | makes HyTES a noisy selection set |

---

## Part D. Candidate changes (what, why, how to measure)

### D1. Pipeline mechanics (no training; each changes the inlier scale, so each gets its own threshold calibration)
1. **Mask the rotation fill** in brute-force matching (pass the valid mask to the coarse matcher / fit). Why: removes junk mutual NNs, makes the pipeline match what pair-level
   tests measured. Cost: none at run time.
2. **Consistent inlier scale:** scale every inlier-count setting (incl. two_pass_min, verify T, rot_override, revoke_weak) with the matcher, then calibrate.
3. **Window evidence:**
   a. window agreement sum: windows of one crop whose homographies place the frame within ~1 sigma of each other add their inliers (new, small code);
   b. pooled RANSAC over all windows (exists, `pool_ransac`);
   c. windows that overlap by at least the footprint (`dense_windows`, exists) or a window grid anchored on the crop centre;
   d. always re-centre: after a candidate is accepted (not only near misses), re-match it on a crop centred on its footprint and score that (extend `two_pass`).
4. **Early exit only after every window of the crop**, or per-window relative early exit.
5. **No query cropping** (`match_canvas = fit`), PyTorch path; measure time.
6. **Relational accept:** (a) `ambiguity_rho` (exists); (b) a small logistic model on candidate-set features (best vs best elsewhere, agreement across windows / candidates / gsd
   retry, scale / height consistency, inlier spread), fitted on dev-set logs, tested on report sets.

### D2. Matcher inference (no training)
1. s250 + L similarity ensemble (pair-level +0.1-0.2 pts at the near-shift threshold) in the pipeline; 2x coarse cost.
2. Agreement across gsd renders (native/1.5 and native/1.0) as a second accept signal.

### D3. Training (only after D1, because the pipeline mechanics decide what a better matcher can show)
1. Labels: per-flight-line joint registration (offset, attitude bias, height scale solved over all frames of a line from many matches + the flight path), so every frame
   gets an accurate label independent of a single LoFTR match; validation positives drawn regardless of matchability.
2. Data: the 94.5 k hif_merged frames; more real thermal at 150-500 m; pairs rendered WITH the pipeline's crop / window mechanics (split windows, fill, early exit) so training
   sees what inference sees.
3. Objective: LoFTR loss + period contrast (hardest negatives = shifted copies in the same window) + L2-SP toward s250; WiSE-FT interpolation s250 <-> fine-tuned as a cheap first test.
4. Capacity: unfreeze the backbone's last stage (low lr, BatchNorm frozen); full softmax attention in the coarse transformer (needs re-training; cost check on Orin).
5. Selection by the pipeline on dev sets, never by pair level alone (pair level and oracle misled twice).

### D4. Calibration (your decision, not a matcher change)
`boresight_deg` and `gsd_scale` / `height_match` already exist in the engine (with a `scripts/fit_boresight.py` named in the code). Fair only if the hidden test flies the d1 aircraft.

---

## Part E. How experiments will be run (protocol)

1. **Dev vs report sets.** Choose only on dev; report the rest, never choose on them.
   - Dev: HyTES held-out (565), P4_val300 (300), tuav_val (1,425). (Caveat to check: s250 was selected on Thermal-UAV validation pairs; if tuav_val shares flights with that, it is
     not clean for s250.)
   - Report: d1 truth, d1 5 km, tuav_test, P4_test300, YoloCA + CanyonLands.
2. **Noise.** Paired bootstrap over frames for every comparison (same frames, two configs): report the difference with a 95 % interval. A change is "real" only if the interval
   excludes 0 on the dev sets combined.
3. **One change at a time against a fixed reference** in the same batch (same code, workers, frames); interactions only after single effects are known.
4. **Thresholds per variant.** Every variant that changes the inlier scale gets its own small calibration grid on dev (accept x fallback x early exit), and is compared at its
   own best dev setting, not at a shared bar.
5. **Instrument once, analyse offline.** A reference run with `log_shadow` + window logging (`LOG_WINDOWS`: every window's inliers and homography) on dev + report sets lets most
   questions (window split, early-exit locks, fill matches, relational features) be answered from logs before spending GPU on fixes.
6. **Contest scoring everywhere** (fix the pair-level scorer to 10 / 6 / 3 / 0 / -20).

---

## Part F. The experiment sequence

| step | what | output | decides | GPU |
|---|---|---|---|---|
| 0.1 | Fix the pair-level scorer; build the bootstrap comparison tool | tools | - | 0 |
| 0.2 | Check tuav_val vs s250's validation flights; P4 diagnostics (mount angle, height scale, error clustering) | facts | whether tuav_val / P4 are clean dev / report sets | 0 |
| 0.3 | Instrumented reference: production and s250-bf x1.0 with log_shadow + window logs, dev + report sets | logs | - | ~1 h |
| 0.4 | Offline from 0.3: how often the true placement is split across windows (by height), how often early exit stopped on a wrong window, share of matches on the fill, which relational features separate right from wrong | measured sizes of C2, C5, C4, C7 | which D1 items are worth GPU | 0 |
| 1.1 | Mask the fill (D1.1) | pipeline A/B with calibration | keep / drop | ~1 h |
| 1.2 | Consistent inlier scale + 2-D calibration (accept x fallback, early exit after) on dev | calibrated reference | the reference for everything after | ~2 h |
| 1.3 | Window evidence variants D1.3 a-d, each calibrated | A/B vs 1.2 | keep best / none | ~3-4 h |
| 1.4 | Early-exit order (D1.4), no-crop canvas (D1.5) | A/B | keep / drop, time cost | ~2 h |
| 1.5 | Relational accept (D1.6): ambiguity_rho sweep; logistic model from 0.3 logs, applied offline then confirmed in the pipeline | A/B | keep / drop | ~1 h |
| 2.1 | s250 + L ensemble in the pipeline (D2.1) | A/B | keep / drop vs 2x cost | ~1 h |
| 3.x | Training track (D3), selected on the best pipeline from steps 1-2 | | | nights |
| - | d1 calibration (D4) | your decision | | - |

Order rationale: steps 0.x cost almost nothing and tell which of the suspected problems are big; steps 1.x fix the mechanics every matcher (current or future) has to pass
through; training comes last because its value can only be judged through a pipeline whose own losses are understood.
