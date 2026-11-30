# Fine-matcher experiments on hif_fine_v1, rounds 1 to 8 (13 Nov 2026)

Scope: the fine matcher only (MINIMA-LoFTR on the rectified 640 x 480 canvas, RANSAC, inlier-count accept, position from the fit).
Data: `hif_fine_v1` on the cluster (hif_merged, land sites only, HyTES-test dropped, sites re-split, labels audited per flight line).
All code: `/scratch/yashm.iitp/hif_fine_v1/ft_code/` (local copy `ft_code/` beside this file). No d1 / Cartosat data in any training or checkpoint choice.

## How every number here is measured

Fixed pairs, matched the way the pipeline matches a pair. For each checkpoint and pair set:
- **T** = the smallest inlier threshold that at most 1 % of impostor pairs pass (the "impostor ceiling"; lower is better).
- **correct** = share of true pairs with inliers >= T and position within 2 sigma of the label (contest sigma).
- **Validation** (`val_val.pkl`): 400 true pairs (half LoFTR-labelled, half RoMa-labelled; includes frames stock LoFTR fails and two 2500 m sites) + 600 impostors from the val sites.
  With 400 positives one standard error of "correct" is about 0.013, so differences under about 0.025 are noise.
- **TUAV**: the Thermal-UAV low-altitude validation of the s250 work (100-119 m), as a guard against losing low altitude.
- The checkpoint rule (`RULE.txt`) was written before any run: admissible = impostor p99 on both sets not higher than its own step 0 and TUAV correct not lower by > 0.01; pick the highest val correct.

## Results in one table (validation)

| Checkpoint | What it is | correct | >= 1000 m | RoMa-labelled frames | T | TUAV T / correct |
|---|---|---|---|---|---|---|
| stock | MINIMA-LoFTR as shipped | 0.703 | 0.606 | 0.625 | 20 | 19 / 0.887 |
| s250 | current production weights | 0.860 | 0.798 | 0.805 | 14 | 14 / 0.983 |
| G s1000 | stock + HyTES pairs (good, hard, RoMa labels) + 40 % TUAV | 0.917 | 0.874 | 0.890 | 19 | 16 / 0.990 |
| I s1250 | as G without the rough "hard" labels | 0.938 | 0.904 | 0.915 | 23 | 14 / 0.993 |
| J s1250 | as I, fine head also trained | 0.935 | 0.899 | 0.905 | 22 | 17 / 0.990 |
| H s1250 | as G from s250 | 0.930 | 0.894 | 0.905 | 20 | 17 / 0.987 |
| K s1250 | as G + mined hard impostors | 0.930 | 0.894 | 0.910 | 21 | 15 / 0.997 |
| **L s1000 (pick)** | G s1000 trained on with mined hard impostors | **0.935** | **0.909** | **0.915** | **19** | **13 / 0.990** |
| M s1250 | as I + CFOG labels | 0.932 | 0.894 | 0.905 | 21 | 17 / 0.997 |
| N s1000 | as G + CFOG labels | 0.930 | 0.894 | 0.910 | 19 | 15 / 0.987 |

## What each round found

**Round 1-2: fine-tuning on HyTES pairs works.** +7 points over s250 and +23 over stock on validation, almost all of it above 1000 m and on frames stock cannot match;
median inliers on true pairs roughly double (130 -> 230). Every variant (init stock or s250, with or without rough labels, with or without the fine head) ends within noise of every other.
s250's low impostor ceiling (T 14) does not survive further training (T 19-23).

**Round 3: two ideas inside the matcher, both negative.**
- Early exit from the coarse transformer (match after 2 / 4 / 6 of 8 layers): zero matches on every checkpoint; averaging layers 6 and 8 costs 4-8 points. A faster, shallower matcher needs training with a loss on intermediate layers.
- A learned accept head on the confidence matrix: never better than the plain inlier count (e.g. G s1000: 0.938 true pairs accepted at 1 % impostors by inliers, 0.938 by a 5-feature head, 0.922 by the confidence-shape head). The accept signal is already in the inlier count.

**Round 4: mined hard impostors, no clear gain.** 10,000 impostor windows matched with G s1000; the 1,637 with >= 11 inliers replayed as 60 % of the negatives. The hardest look-alikes are
repetitive ground (oil fields, street grids). Neither run lowered T on HyTES; low-altitude TUAV T fell 16 -> 13 for the continued run. Contamination: a few "other site" impostors at Rooiberg
(131-215 inliers) are true matches from an overlapping neighbouring box.

**Round 5a: the geometry of the fit (no training).** Hypothesis was that the free 8-DOF homography sets the impostor ceiling. Wrong: a 4-DOF similarity leaves T almost unchanged.
But the similarity gives better positions: accepted-but-wrong answers mostly disappear (G s1000 val: 2.1 % -> 0.3 %; s250 with run-time metadata errors: 5.7 % -> 2.3 %), correct +1.5 to +3 points
on every checkpoint, also with yaw +-5 deg / height +-10 % metadata errors. On the laptop d1 run (accept unchanged, position from the similarity) it is neutral: 2,598 vs 2,588 points on the 301
frames completed, same mean error 5.67 m; d1 already has 0 wrong answers, so there was nothing to fix there.

**Round 5b: model-free labels (CFOG).** Translation-only registration of the rendered frame to the map by CFOG (oriented-gradient channels, polarity-free) matches RoMa's agreement with the
LoFTR labels on the same 1,459 frames (median 1.7 px, <= 4 px 0.95 vs 0.93, > 10 px 0.006 vs 0.005), with no learned model. Plain gradient correlation is weaker; intensity correlation fails.
(The originally proposed bar, 90 % within 2 px, is impossible: the labels themselves carry about 1.7 px of noise.)
- As an independent audit of the held-out labels: 2.5 % of val LoFTR labels and 0 % of RoMa labels disagree by > 4 px, none by > 8 px; 3 distinct val frames among the 400 positives, all within the scoring tolerance.
- As new training labels (2,322 frames that had only a per-line offset): no measurable gain (runs M, N track their controls).
- Limits: translation only (no rotation / scale search); weak on flat textureless ground.

## Blind test (run once, after the pick)

Test sites (HillerMountains, GrandBlanco, NSanJacinto, TrevisoIT, SwartbergBox7ZA, CederbergBox8ZA, MohaveAZ, YavapaiAZ), 400 true pairs + 600 impostors, `val_test.pkl`, job 807420.
Only the pick was chosen in advance; the other rows are reference.

| Checkpoint | Position fit | correct | < 1000 m | >= 1000 m | T | impostor p99 |
|---|---|---|---|---|---|---|
| **L s1000 (pick)** | homography | **0.993** | 0.988 | 1.000 | 19 | 18 |
| L s1000 (pick) | similarity | 0.990 | 0.984 | 1.000 | 18 | 17 |
| N s1000 | homography | 0.993 | 0.988 | 1.000 | 20 | 19 |
| G s1000 | homography | 0.988 | 0.980 | 1.000 | 21 | 20 |
| G s1000 | similarity | 0.993 | 0.988 | 1.000 | 19 | 18 |
| s250 | homography | 0.975 | 0.964 | 0.993 | 14 | 13 |
| s250 | similarity | 0.983 | 0.972 | 1.000 | 12 | 11 |
| stock | homography | 0.873 | 0.821 | 0.959 | 22 | 21 |
| stock | similarity | 0.887 | 0.845 | 0.959 | 18 | 17 |

Reading: the ordering holds (fine-tuned > s250 > stock), but the test pairs are much easier than validation (s250 already at 0.975; the test positives are mostly
LoFTR-matchable frames and have few above 1000 m), so the fine-tune's margin over s250 here is +1.8 points, not the +7 seen on validation. The similarity fit helps
stock and s250 (+1.4, +0.8) and is neutral on the fine-tuned weights. The impostor maximum (118-206) comes from overlapping neighbouring maps (e.g. the two South African
boxes), not from chance matches; p99 is the meaningful number. The test set is now used; any further choice must not look at it.

## Pipeline benchmarks (full pipeline, repo_v4 copy `hif_fine_v1/repo_bench`, 13 Nov evening)

Sets: d1 with the organiser metadata (search centre at the truth, `hif_d1truth`; verified byte-identical metadata, raw image hashes match), d1 with the 5 km simulated prior (`d1raw`),
7 HyTES bench flights. Accuracy = contest points / 10 per frame; (n) = wrong answers.

| Set | s250 (production) | L s1000, thr 27/35 | L, thr 37/47 | L, LoFTR cut-off 0.10, thr 56/72 | **L, cut-off 0.05, thr 68/88** |
|---|---|---|---|---|---|
| d1, prior at truth | 0.869 (1) | 0.886 (3) | 0.885 (1) | 0.884 (1) | **0.896 (1)** |
| d1, 5 km prior | 0.877 (0) | 0.889 (2) | 0.892 (0) | 0.890 (0) | **0.902 (0)** |
| HyTES held-out flights (565) | 0.606 (3) | 0.642 (6) | 0.650 (4) | 0.660 (6) | **0.680 (3)** |
| YoloCA + CanyonLands (180) | **0.926 (1)** | 0.836 (8) | 0.831 (8) | 0.788 (11) | 0.831 (9) |

- Accept thresholds were scaled from the validation impostor ceiling (never from d1): 27 x 19/14 = 37; x 29/14 = 56; x 35/14 = 68.
- The configuration was chosen on the HyTES held-out flights; d1 is reported, not used to choose.
- Open problem: YoloCA. On repetitive farm fields every L variant gives 8-11 confident wrong answers (84-339 inliers) against production's 1. No threshold fixes it.
- Truth-masked runs (true spot removed, bench flights): look-alikes accepted at the default 27: s250 21, L 51; L at 37: 25 (96 % of right answers kept); L at 50: 8 (90 % kept).
- The similarity position fit (round 5a) in the pipeline: no gain on the bench flights' wrong answers, neutral elsewhere; not adopted.

**INVALID, do not quote:** the first benchmark's d1 / HN120 rows (s250 0.763, L 0.770, L+sim 0.758; tags `hif_bench_*`). The cluster set `eval/sets/d1` holds already-undistorted images
that the pipeline undistorts again, with a search centre 2.6 km off. Their HyTES rows are valid. `HN120raw` is unusable in this code (8-bit images).

### Second benchmark batch (cut-off and threshold variants, same sets)

| Configuration | d1, prior at truth | d1, 5 km prior | HyTES held-out | YoloCA + CanyonLands |
|---|---|---|---|---|
| Production (s250, cut-off 0.2, thr 27/35) | 0.869 (1) | 0.877 (0) | 0.606 (3) | 0.926 (1) |
| **s250, cut-off 0.05, thr 52/68** | 0.898 (1) | 0.905 (0) | 0.653 (3) | 0.859 (6) |
| **L, cut-off 0.05, thr 68/88** (repeat run identical) | 0.896 (1) | 0.902 (0) | 0.680 (3) | 0.831 (9) |
| L, cut-off 0.02, thr 77/100 | 0.911 (1) | 0.912 (0) | 0.672 (6) | 0.840 (9) |
| L, cut-off 0.05, thr 50/65 | 0.914 (2) | 0.922 (0) | 0.661 (9) | 0.838 (9) |
| N, cut-off 0.05, thr 68/88 | 0.910 (1) | 0.919 (0) | 0.649 (9) | 0.849 (8) |

- Most of the d1 gain comes from the cut-off, not the fine-tuning: production's own weights gain 2.8 points from it. The fine-tuned weights add only at altitude (+2.7 on the held-out flights).
- Looser settings score higher on d1 and triple the wrong answers on the held-out flights; choosing on d1 would mislead.
- Every lowered cut-off loses on YoloCA (repeating fields, errors at multiples of a ~72 m period). Single-window diagnostic (round 9): L and s250 alias equally (~2 %) on true windows of
  frames with good labels; in the pipeline the wrong answers come from a neighbouring crop out-scoring the crops at the truth, or from a period-shifted match inside the right crop.
- Candidate-agreement rule (pool candidates within 30-60 m) tested offline on production's logged candidates: neutral (no look-alike problem there). The test on L is pending.
- Queued, not yet read: metadata-error runs (yaw 10 deg, scale 10 %), truth-masked runs at cut-off 0.05, tuav_test + P4_test300, for production / s250 c05 / L c05 (tags `hif_b6_*`).

### Third benchmark batch: layer-8 brute force in the pipeline, other datasets, wrong metadata

Brute force in the pipeline = LoFTR cut-off 0 (every mutual nearest neighbour), fine stage skipped (`NADIR_COARSE_ONLY`), RANSAC at 8 px, every inlier setting scaled by the
validation impostor ceiling (L x5: 135/175, early exit 300; s250 x3.9: 106/138, early exit 236). 24 workers on 2 GPUs.

| Configuration | d1, prior at truth | d1, 5 km prior | HyTES held-out | YoloCA + CanyonLands |
|---|---|---|---|---|
| Production | 0.869 (1) | 0.877 (0) | 0.606 (3) | 0.926 (1) |
| s250, layer-8 brute force | 0.900 (5) | 0.913 (2) | 0.674 (6) | **0.931 (3)** |
| L, layer-8 brute force | **0.918 (3)** | **0.921 (2)** | 0.659 (12) | 0.869 (7) |

Brute force took effect (median inliers of d1 answers 202 -> 461); more answers in the +10 band (438 vs 415 for L c05); no speed gain measured (0.40 vs 0.31 s per candidate, different worker
count and early exit, so not comparable).

Datasets never used for any choice:

| Dataset | Production | s250, cut-off 0.05 | L, cut-off 0.05 |
|---|---|---|---|
| tuav_test (2,350 frames, Changsha, 1280 x 1024 camera) | 0.917 (3) | **0.927 (8)** | 0.882 (39) |
| P4_test300 (300 frames) | 0.764 (1) | **0.766 (1)** | 0.754 (2) |

L's 39 wrong answers on tuav_test are all confident (70-134 inliers), ~300 m altitude, 96-200 m off: the same period-shift aliasing as YoloCA. The fine-tuned weights are NOT more general.

Wrong metadata (yaw 10 deg, scale 10 %):

| Set | Production | s250, cut-off 0.05 | L, cut-off 0.05 |
|---|---|---|---|
| d1, prior at truth | 0.722 (0) | **0.737 (0)** | 0.730 (0) |
| HyTES held-out | 0.308 (11) | 0.373 (4) | **0.393 (5)** |
| YoloCA + CanyonLands | 0.628 (0) | **0.648 (1)** | 0.603 (6) |

Known flaw in the cut-off runs: the early exit stayed at 60 while the accept threshold rose to 68 (L) / 52 (s250); a crop could stop scanning below the accept threshold, so those
numbers are slightly pessimistic.

### Oracle test: the fine stage alone, every matcher incl. RoMa (14 Nov, 00:00)

One crop centred on the truth (true) and one crop 700 m beside it (impostor; crops grow with altitude, so only WRONG placements from it count). Loose acceptance, every candidate
logged, threshold per matcher = inliers at which 1 % of its own wrong placements pass (pooled over datasets). Same frames for every matcher (RoMa's subset: d1 120, HyTES bench 405,
YoloCA 80, tuav_test 120). Points per frame from the fine stage only (wrong answers):

| Matcher | d1 | HyTES bench | YoloCA | tuav_test | right placement if always accepted (d1 / HyTES) |
|---|---|---|---|---|---|
| stock | 5.78 (0) | 4.62 (12) | 4.45 (4) | 6.67 (11) | |
| s250 (production) | 6.32 (1) | 5.49 (5) | 7.05 (0) | 8.38 (4) | 0.963 / 0.736 |
| s250, cut-off 0.05 | 7.07 (1) | 6.41 (4) | 7.28 (2) | 8.77 (4) | |
| L | 6.85 (1) | 6.17 (3) | 7.33 (2) | 8.32 (4) | |
| L, cut-off 0.05 | 7.18 (0) | 6.43 (7) | 7.45 (2) | 8.47 (4) | |
| **s250 brute force** | **7.82 (0)** | **6.88 (4)** | 7.08 (3) | **8.97 (3)** | 0.947 / 0.762 |
| L brute force | 7.22 (0) | 6.80 (5) | **7.70 (2)** | 8.77 (3) | |
| RoMa (MINIMA-RoMa large) | 3.63 (0) | 5.03 (3) | 6.97 (1) | 8.88 (0) | 0.667 / 0.696 |

RoMa: 5 s per frame vs ~0.5 s; it places the frame correctly only 67 % of the time on d1 even when always accepted, so its low d1 score is placement, not threshold.
Strong on tuav_test (no wrong answers) and YoloCA. The pair-level comparison agrees (RoMa 0.838 HyTES val, 0.847 TUAV val, 629 ms per pair).
Caveats: RoMa's tuav_test impostor set is 74 frames (2 of 4 workers stopped with CancelledError); stock / s250 / L impostor runs lost ~7 % of frames to GPU memory.

## Round 11 (14 Nov night): precision, near-shift negatives, dense correlation

**d1 position error is mostly a camera-mount angle, not the matcher** (oracle o0, true crop): every matcher (s250, s250-bf, L-bf, RoMa) misplaces d1 frames sideways in the aircraft's
body frame by ~1.2 deg (6 m at 300 m), for every heading and roll; absent on tuav_test and YoloCA (`d1_body.py`, `d1_body2.py`). Fitted on one half of d1, applied to the other
(`d1_bore_cv.py`, 20 splits): within 1 sigma 0.84 -> 0.92 (s250-bf), 0.82 -> 0.89 (L-bf); points per frame (accept all) +0.3. Not applied anywhere: it is a calibration of the d1 aircraft.

Pair level (`hif_r11.py`, `hif_corr.py`, `r11_report.py`; cmp_pairs; T at 1 % random impostors; TN at 1 % near-shift impostors):

| s250, variant | hif_val correct / +10 / pts | bench pts | tuav pts | near-shift above T | hif pts at TN |
|---|---|---|---|---|---|
| brute force, similarity 8 px | 0.948 / 0.930 / 9.30 | 9.50 | 9.97 | 0.106 | 9.11 |
| + sub-cell positions | 0.950 / 0.925 / 9.35 | 9.54 | 9.97 | 0.105 | 9.19 |
| + ratio test 0.97 / 0.93 / 0.88 | 9.31 / 9.20 / 8.94 | | | 0.086-0.100 | lower |
| MAGSAC homography | 0.912 / 0.845 / 8.65 | 9.07 | 9.95 | 0.043 | 8.68 |
| dense correlation (yaw x scale x translation), best accept signal | 0.873 / 0.848 / 8.55 | 8.26 | 9.33 | 0.053 | 8.62 |

Sub-cell: median error 0.35 -> 0.30 sigma, but the label noise (~1.7 px) hides it at pair level; tested on d1 GPS truth in the oracle. Ratio test, MAGSAC, dense correlation: no gain.

Training with near-shift negatives (HIF_NEGN=0.5: half of the impostors are the same map just beside the footprint), 1000 steps, 40 % TUAV; rule `RULE11.txt` (bf/sim):

| checkpoint | hif_val correct / pts | bench pts | tuav pts | near-shift above T | |
|---|---|---|---|---|---|
| s250 (init) | 0.948 / 9.30 | 9.50 | 9.97 | 0.106 | |
| R11a s250+negN s500 | 0.953 / 9.46 | 9.32 | 9.90 | **0.067** | **pick** |
| R11a s1000 | 0.960 / 9.45 | 9.50 | 9.87 | 0.072 | |
| L (init) | 0.955 / 9.40 | 9.44 | 9.90 | 0.076 | |
| R11b L+negN s500 | 0.935 / 9.14 | 9.29 | 9.70 | 0.048 | |
| R11b s1000 | 0.955 / 9.41 | 9.48 | 9.87 | 0.074 | **pick** |

### Round 11 oracle (fine stage alone, true crop / 700 m beside, pooled T at 1 % of wrong beside-crop placements; points per frame, wrong answers)

| matcher | T | d1 | HyTES | YoloCA | tuav_test | mean |
|---|---|---|---|---|---|---|
| s250 brute force | 121 | 7.72 (0) | 6.76 (9) | 7.38 (6) | 9.45 (8) | 7.83 |
| L brute force | 168 | 7.26 (0) | 6.88 (8) | 7.38 (4) | 9.04 (8) | 7.64 |
| R11a (s250 + near-shift negatives) brute force | 164 | 7.17 (0) | 6.86 (8) | 7.49 (7) | 9.23 (11) | 7.69 |
| R11b (L + near-shift negatives) brute force | 189 | 6.98 (0) | 6.60 | 7.30 | 8.23 | |

- Near-shift training does NOT carry over to the fine stage: fine-tuning raises the inliers of wrong placements on the beside crops as much as of right ones (T 121 -> 164), so the gain at pair level disappears. s250 brute force stays the best fine stage.
- Sub-cell positions (pipeline switch NADIR_SUBCELL): no gain against GPS truth either (d1 within 1 sigma 0.841 vs 0.844; YoloCA / HyTES slightly worse). Dropped.
- Accept score (`oracle_score.py`): plain inliers beat inliers x hull, rotation / scale vetoes (a 3 deg rotation veto destroys d1: its true answers carry real rotation).
- **Altitude-dependent threshold** (`oracle_band.py`, `oracle_low.py`): wrong placements below 200 m reach far fewer inliers (1 % level 76 vs 121 pooled). Calibrating that band on d1 would be tuning on d1,
  so the factor comes from the Thermal-UAV 100-119 m pair-level impostors instead (tuav_val T / hif_val T, bf homography: s250 0.80, L 0.69, R11a 0.62). With T x factor below 200 m:
  s250-bf d1 7.72 -> 8.21 (2 wrong), L-bf 7.26 -> 8.14 (0 wrong); other sets unchanged (they fly higher). 8.21 is the d1 accept-all level of the true crop: the d1 fine stage is saturated
  apart from the camera-mount angle and the 1-2 sigma scatter. Pipeline switch: NADIR_LOWALT_THR="factor:below_m" (ir_engine.thr_of, default off).
- Two-matcher agreement (s250-bf placement accepted at a lower bar when L-bf agrees, `oracle_agree2.py`): +0.15 points mean but about twice the impostor passes; not adopted.

### Round 11 pipeline batch (job 807798, repo_bench, 24 workers on 2 GPUs, same code for every row; accuracy = points / 10 per frame, wrong answers)

| configuration | d1 truth | d1 5 km | HyTES held-out | YoloCA + Canyon | tuav_test | mean of 5 | P4_test300 |
|---|---|---|---|---|---|---|---|
| production | 0.869 (1) | 0.877 (0) | 0.606 (3) | 0.926 (1) | 0.917 (3) | 0.839 | **0.764 (1)** |
| **s250 brute force** | 0.900 (5) | 0.913 (2) | **0.674 (6)** | **0.931 (3)** | **0.938 (15)** | **0.871** | 0.744 (6) |
| L brute force | **0.920 (3)** | **0.921 (2)** | 0.659 (12) | 0.869 (7) | 0.930 (23) | 0.860 | 0.737 (5) |
| s250 bf, low-altitude threshold x0.80 | 0.894 (7) | 0.897 (6) | 0.674 (6) | 0.931 (3) | 0.938 (15) | | |
| L bf, low-altitude threshold x0.69 | 0.888 (9) | 0.864 (13) | 0.659 (12) | 0.869 (7) | 0.930 (23) | | |
| R11a bf, low-altitude threshold x0.62 | 0.861 (14) | 0.868 (13) | 0.670 (8) | 0.892 (5) | 0.937 (19) | | |

Wrong metadata (yaw 10 deg, scale 10 %): production 0.722 / 0.308 / 0.628 (d1 / HyTES / YoloCA), s250-bf **0.775 (0) / 0.417 (8) / 0.654 (3)**, L-bf 0.785 (0) / 0.406 (14) / 0.586 (8).

- production and s250-bf reproduce the earlier runs exactly (same frames, same numbers).
- The low-altitude threshold that won in the oracle LOSES in the pipeline: in the pipeline the competitors are retrieval look-alikes, which out-match the 700 m beside crops of the oracle; a lower bar lets them in before later stages find the right spot. Not adopted. The oracle is good for comparing matchers, not for setting thresholds.
- Cascade (production's answer when it accepts, else s250-bf; `cascade.py`, exact from the logs): worse than s250-bf alone (d1 0.895, tuav 0.914). s250-bf's extra wrong answers are on frames production also fails.
- Wrong answers of s250-bf have fitted-scale / given-height mismatches on HyTES and tuav, but no veto separates them without losing right answers on tuav (heights are noisy there).
- d1-only effects found in the logs (not applied, calibration of the d1 aircraft): every right d1 answer fits a height ~6 % above the metadata (others 0-1 %); positions with the matched height:
  d1 +0.013 accuracy, HyTES -0.005, YoloCA -0.004, tuav 0. Together with the ~1.2 deg sideways mount angle.
- Training runs R11c (s250, all impostors near-shift) and R11d (stock + near-shift): pair level within noise of R11a (bf/sim pts 9.42-9.47, near-shift above T 0.06-0.09); since R11a did not carry into the oracle, not run in the pipeline.

### Round 12 (14 Nov afternoon): accept bar of s250 brute force (job 808033), choice on HyTES held-out

| s250-bf, every inlier setting x | d1 truth | d1 5 km | HyTES held-out | YoloCA+Canyon | tuav_test | P4 |
|---|---|---|---|---|---|---|
| 0.85 | 0.899 (6) | 0.902 (5) | 0.648 (12) | 0.914 (4) | 0.929 (24) | 0.730 (7) |
| 1.00 (106 / 138) | 0.900 (5) | 0.913 (2) | 0.674 (6) | 0.931 (3) | 0.938 (15) | 0.744 (6) |
| 1.15 * | 0.916 (2) | 0.922 (0) | 0.684 (4) | 0.942 (2) | 0.946 (5) n1335 | 0.754 (5) n276 |
| **1.30 (138 / 179)** | **0.920 (1)** | **0.924 (0)** | 0.683 (3) | **0.942 (2)** | **0.950 (4)** | 0.751 (4) |
| production | 0.869 (1) | 0.877 (0) | 0.606 (3) | 0.926 (1) | 0.917 (3) | 0.764 (1) |

\* x1.15: some tuav_test / P4 workers failed (GPU memory: the round-12 pair test shared the GPUs); incomplete.
A higher bar removes most confident wrong answers and LOSES NOTHING: a frame rejected at top-5 is answered right by a later stage (the optimistic offline estimate `pipe_wrong.py`
said the opposite; the pipeline is the only valid test). Sweep continues (x1.5 / 1.75 / 2.0, L-bf x1.3 / 1.6).

Pair level (`hif_r12.py`): an absolute cosine floor on the mutual NNs does nothing up to 0.5 and hurts at 0.6 (every MNN, right or wrong, has cosine > 0.5: the features are not calibrated).
s250 + L ensemble (mean similarity matrix): hif_val pts at the near-shift threshold 9.30 vs 9.11 (s250) / 9.20 (L), bench 9.63 vs 9.50 / 9.44; a candidate for later (2x matching cost).

## Round 6-8: matching straight from the coarse features (no training)

Validation, similarity fit, correct / within 1 sigma:

| Matching | stock | s250 | L s1000 |
|---|---|---|---|
| Shipped model (confidence cut-off 0.2 + fine stage) | 0.738 / 0.688 | 0.877 / 0.820 | 0.938 / 0.865 |
| Shipped model, cut-off 0.05 | 0.762 / 0.730 | 0.922 / 0.858 | 0.955 / 0.897 |
| Layer-8 features, mutual nearest neighbours, RANSAC at 8 px (16 ms vs 29 ms per pair) | 0.752 / 0.735 | 0.948 / 0.930 | 0.955 / 0.930 |
| Backbone features only (no transformer) | 0.925 / 0.865 | same | same |
| Layers 2 / 4 / 6; last layer's value or query-key vectors | <= 0.43; <= 0.27 | | |

Why it works (round 8, verified): LoFTR already pairs mutual nearest neighbours, then drops pairs whose dual-softmax confidence is under 0.2. On true pairs, 55 % (s250) and 40 % (L) of the
label-consistent matches sit under 0.2 and are thrown away (e.g. s250: 149 matches per pair at confidence 0.1-0.2, 73 % of them right). The confidence splits probability among similar cells,
so cross-modal repetitive ground gets low confidence even when the best cell is right; RANSAC filters better than the cut-off.
Checks: no position-encoding shortcut (impostor matches joining a cell to itself: 0.1 %; gain holds at every window shift); holds on a second, out-of-sample pair set with yaw / height
errors (s250: 0.854 -> 0.932).

Translation voting instead of RANSAC (round 8): equal to RANSAC with exact metadata (0.948), but collapses with run-time metadata errors (s250 0.853, within 1 sigma 0.62 vs 0.932 / 0.887 for
RANSAC), because a yaw or height error is not a translation. Its peak / second-peak ratio is no better an accept signal than the vote count. Not usable as is.

In the pipeline, a lower cut-off helps only partly (table above): 0.10 no gain, 0.05 +1 to +3 points; more matches also feed the aliasing at YoloCA.

## What I would do next, in order

1. **Ship candidate: production weights (s250) with LoFTR cut-off 0.05, thresholds 52/68.** Gains on d1 (+2.8), HyTES held-out (+4.7), tuav_test (+1.0), wrong metadata; level on P4.
   Loses on YoloCA (0.859 vs 0.926). Before shipping: fix the early-exit flaw (scale it with the thresholds) and confirm on the frozen midterm code.
2. **Tighten s250 brute force.** It is the only configuration that beats production everywhere, YoloCA included; its weakness is wrong answers (5 on d1). Two or three tighter threshold
   levels, chosen on the HyTES held-out flights, then tuav_test / P4 / wrong metadata.
3. **Drop the fine-tuned weights (L, N) for now.** Their gain is real only on high-altitude HyTES; on tuav_test they make 13x more confident wrong answers, and on YoloCA 9x.
   If fine-tuning resumes, it must train against period-shifted near matches (same map, 50-400 m off) and be validated on tuav_test-like low-altitude scenes.
4. A task-specific matcher only after 1-3.

## Not done / caveats
- The laptop d1 run stopped at frame 301 of 500 (laptop GPU out of memory, then the driver lost its worker); the comparison uses those 301 frames.
- The blind test set is spent; the bench flights have now been used to choose the cut-off, so they are no longer a clean hold-out for further choices.
- All pipeline benchmarks ran on a copy of repo_v4, not the frozen midterm code.
- Impostors are random places plus mined look-alikes, not retrieval candidates of the real pipeline.
