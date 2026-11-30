# Every comparison so far: numbers, data, how to read them (14 Nov 2026)

Scope: the fine matcher (MINIMA-LoFTR fine stage, rectified 640 x 480 canvas, RANSAC, inlier-count accept). Details per round: FINETUNE_ROUNDS.md. No d1 / Cartosat data was used to train or choose anything.

## 0. The three kinds of measurement (do not compare numbers across kinds)

| Kind | What runs | Score | Follows contest scoring? | Used for |
|---|---|---|---|---|
| Pair level | one query canvas vs one map window, fixed pickled pairs | share correct = accepted (inliers >= T, T = 1 % impostor level) AND within 2 sigma; "pts" = +10 / +6 / -20 for every answer beyond 2 sigma | NO (yes/no at 2 sigma; pts treats 2-8 sigma as -20, contest gives +3 / 0) | ranking checkpoints and inference variants quickly |
| Oracle | the real fine stage on ONE crop at the truth (true) and ONE crop 700 m beside (impostor), loose accept, every candidate logged | contest points per frame (10 / 6 / 3 / 0 / -20), threshold T per matcher at 1 % of its own wrong beside-crop placements, pooled over datasets | yes | comparing matchers on the same crops, without retrieval |
| Full pipeline | retrieval + fine stage + fallbacks, harness `run_local.py` | accuracy = mean contest points / 10 per frame; (n) = answers scoring -20 | yes (checked against the contest formula) | the final choices |

sigma = sqrt(8^2 + (3 h / f)^2) m: ~8-9 m at d1 heights, ~19 m median on HyTES bench flights.

## 1. Datasets

| Set | Frames / pairs | What it is | Altitude | Truth quality | Role |
|---|---|---|---|---|---|
| d1, prior at truth (`hif_d1truth`) | 500 frames | organiser's public set, real thermal 320 x 256 (f = 200 px), Cartosat PAN map | ~100-400 m (2/3 below 200 m) | organiser GPS; d1 aircraft has a ~1.2 deg sideways mount angle and heights ~6 % low (found here) | reported, never used to choose |
| d1, 5 km prior (`d1raw`) | 500 | same frames, simulated 5 km search prior | same | same | reported |
| HyTES held-out flights | 565 (ControlledRelease 90 + 25, MeteorCrater 150, AgulhasBox5ZA 150 + 150) | HyTES airborne thermal rendered to a UAV camera, satellite maps of the hif set | ~300-3000 m | raw GPS `lat_gtruth`, NOT corrected for per-flight-line offsets (up to 81 m): right placements can score +6 or worse | threshold / config choice |
| YoloCA + CanyonLands | 180 (120 + 60) | HyTES, repetitive farm fields (YoloCA) | high | as above | reported; aliasing test |
| tuav_test | 2,350 | Thermal-UAV test, Changsha, real 1280 x 1024 camera | ~300 m | dataset GPS | reported, never used to choose |
| P4_test300 | 300 | another real thermal set | low | dataset GPS | reported |
| Pair sets: hif_val | 995 (400 true, ~595 impostors) | val sites LaPlata, AlisoCanyonNHigh, TargetArea4, PaduaIT, WinelandsBox2ZA | 350-3000 m (no true pairs at 1000-2500 m) | audited labels (line offsets corrected); half LoFTR-labelled, half RoMa-labelled | checkpoint choice |
| bench pairs | 457 true | bench sites incl. YoloCA, run-time metadata errors | high | audited labels | reported (spent for choice) |
| near-shift impostors | 857 | same map, one window beside the footprint | as above | - | aliasing guard |
| tuav_val | 600 (300 / 300) | Thermal-UAV low altitude | 100-119 m | labels | low-altitude guard |
| blind test (`val_test`) | 1,000 (400 / 600) | 8 test sites | mostly < 1000 m | audited labels | run once, spent |
| Training | 14,113 labelled frames (7,100 good, 4,863 hard, ~2,100 RoMa), 23 sites + 40 % Thermal-UAV pairs | | 300-3000 m + 100-119 m | | |

One standard error: pair level with 400 true pairs ~0.013 (differences < 0.025 are noise); pipeline d1 500 frames ~0.01-0.015.

## 2. Fine-tuning rounds 1-5 (pair level, hif_val, homography fit, cut-off 0.2)

| Checkpoint | correct | >= 1000 m | RoMa-labelled | T | TUAV T / correct |
|---|---|---|---|---|---|
| stock | 0.703 | 0.606 | 0.625 | 20 | 19 / 0.887 |
| s250 (production) | 0.860 | 0.798 | 0.805 | 14 | 14 / 0.983 |
| G s1000 (stock + HyTES) | 0.917 | 0.874 | 0.890 | 19 | 16 / 0.990 |
| I s1250 (no hard labels) | 0.938 | 0.904 | 0.915 | 23 | 14 / 0.993 |
| L s1000 (pick: G + mined impostors) | 0.935 | 0.909 | 0.915 | 19 | 13 / 0.990 |
| others (H, J, K, M, N) | 0.930-0.935 | | | 19-22 | |

Blind test (once): L 0.993, N 0.993, G 0.988, s250 0.975, stock 0.873 (test pairs easier than val).
Read: fine-tuning on HyTES gains at pair level, mostly above 1000 m; all variants within noise of each other; impostor ceiling T rises (14 -> 19-23).

## 3. Inside the matcher (pair level, hif_val, similarity fit; correct / within 1 sigma)

| Matching | stock | s250 | L |
|---|---|---|---|
| shipped (cut-off 0.2 + fine stage) | 0.738 / 0.688 | 0.877 / 0.820 | 0.938 / 0.865 |
| cut-off 0.05 | 0.762 / 0.730 | 0.922 / 0.858 | 0.955 / 0.897 |
| layer-8 brute force (every mutual NN, no fine stage, RANSAC 8 px) | 0.752 / 0.735 | 0.948 / 0.930 | 0.955 / 0.930 |
| backbone features only | 0.925 / 0.865 (same for all) | | |
| layers 2 / 4 / 6 | <= 0.43 | | |

Speed: brute force 16-18 ms vs 29-31 ms per pair. Why it works: 55 % (s250) / 40 % (L) of the right matches have LoFTR confidence < 0.2 and are thrown away by the shipped cut-off.

## 4. Round 10/11: matchers and inference variants (pair level, cmp pairs)

| Matcher / variant | hif_val correct | +10 | pts* | bench pts* | tuav_val correct | near-shift above T | ms/pair |
|---|---|---|---|---|---|---|---|
| RoMa (MINIMA-RoMa large, stock) | 0.838 | | | | 0.847 | | 629 |
| s250 brute force, sim fit | 0.948 | 0.930 | 9.30 | 9.50 | 0.997 | 0.106 | ~18 |
| L brute force, sim fit | 0.955 | 0.930 | 9.40 | 9.44 | 0.997 | 0.076 | ~16 |
| s250 bf + sub-cell | 0.950 | 0.925 | 9.35 | 9.54 | 0.997 | 0.105 | |
| s250 bf + ratio test 0.97 | 0.943 | 0.915 | 9.31 | 9.44 | 0.997 | 0.086 | |
| s250 MAGSAC | 0.912 | 0.845 | 8.65 | 9.07 | 0.997 | 0.043 | |
| s250 dense correlation (best signal) | 0.875 | 0.850 | 8.55 | 8.26 | 0.947 | 0.053 | ~330 |
| s250 + L similarity ensemble | 0.955 | 0.930 | 9.40 | 9.70 | 0.997 | 0.081 | ~2x |
| cosine floor 0.2-0.5 | no change | | | | | | |

\* pair-level pts are stricter than the contest (2-8 sigma counted as -20).

Near-shift training (round 11, picks by RULE11): s250+negN s500 0.953 / 9.46 / near 0.067; L+negN s1000 0.955 / 9.41 / 0.074; all-negN and stock+negN within noise.
Read: at pair level brute force wins clearly; near-shift negatives cut look-alike passes by a third for s250; RoMa is below fine-tuned LoFTR and 20-35x slower.

## 5. Oracle (fine stage alone; points per frame, (wrong answers))

All frames (d1 320, HyTES 625, YoloCA 120, tuav_test 320):

| Matcher | T | d1 | HyTES | YoloCA | tuav_test |
|---|---|---|---|---|---|
| stock | 36 | 5.51 (0) | 4.17 (24) | 3.90 (7) | 6.53 (29) |
| s250 | 32 | 6.28 (1) | 5.05 (11) | 6.62 (2) | 8.11 (14) |
| s250 cut-off 0.05 | 53 | 7.19 (1) | 6.04 (7) | 7.10 (4) | 8.59 (11) |
| L | 46 | 6.64 (2) | 5.70 (9) | 7.18 (4) | 8.41 (9) |
| L cut-off 0.05 | 81 | 7.12 (0) | 6.15 (12) | 7.35 (4) | 8.22 (12) |
| **s250 brute force** | 121 | **7.72 (0)** | 6.47 (9) | 7.02 (6) | **8.88 (8)** |
| L brute force | 168 | 7.26 (0) | **6.62 (8)** | **7.38 (4)** | 8.57 (8) |
| R11a (s250 + near-shift) bf | 164 | 7.17 (0) | 6.61 (8) | 6.92 (7) | 8.46 (11) |
| R11b (L + near-shift) bf | 189 | 6.98 (0) | 6.60 (7) | 7.30 (4) | 8.23 (11) |

(oracle_report.py. The later offline scripts oracle_score / oracle_band / oracle_low read only the merged files and score slightly differently, e.g. s250 bf 7.72 / 6.76 / 7.38 / 9.45;
their numbers were only compared with each other, never with this table.)

RoMa's subset (d1 120, HyTES 405, YoloCA 80, tuav_test 120; same frames for all rows):

| Matcher | d1 | HyTES | YoloCA | tuav_test | right placement if always accepted d1 / HyTES |
|---|---|---|---|---|---|
| stock | 5.78 (0) | 4.62 (12) | 4.45 (4) | 6.67 (11) | |
| s250 | 6.32 (1) | 5.49 (5) | 7.05 (0) | 8.38 (4) | 0.963 / 0.736 |
| L | 6.85 (1) | 6.17 (3) | 7.33 (2) | 8.32 (4) | |
| s250 bf | **7.82 (0)** | **6.88 (4)** | 7.08 (3) | **8.97 (3)** | 0.947 / 0.762 |
| L bf | 7.22 (0) | 6.80 (5) | **7.70 (2)** | 8.77 (3) | |
| RoMa | 3.63 (0) | 5.03 (3) | 6.97 (1) | 8.88 (0) | 0.667 / 0.696 |

Caveats: RoMa stock weights (LoFTR rows partly fine-tuned on thermal), default RoMa settings, tuav impostor set 74 frames for RoMa; LoFTR impostor runs lost ~7 % of frames to GPU memory; pooled T is dominated by HyTES impostors, so absolute levels are low for every matcher (s250 on d1: 8.76 if every answer were accepted).
Accept-score alternatives (inliers x hull, rotation / scale vetoes, per-band T): none beat plain inliers in the pipeline.

Precision on the true crop (oracle o0, accept all), d1: within 1 sigma 0.84-0.88; after removing a 1.2 deg body-frame angle fitted on the other half of d1: 0.89-0.92. Not present on tuav_test / YoloCA.

## 6. Full pipeline (accuracy = points / 10 per frame, (wrong answers))

Earlier batches (13 Nov, same sets):

| Configuration | d1 truth | d1 5 km | HyTES held-out | YoloCA+Canyon |
|---|---|---|---|---|
| production (s250, cut-off 0.2, thr 27/35) | 0.869 (1) | 0.877 (0) | 0.606 (3) | 0.926 (1) |
| L, thr 27/35 | 0.886 (3) | 0.889 (2) | 0.642 (6) | 0.836 (8) |
| L, cut-off 0.05, thr 68/88 | 0.896 (1) | 0.902 (0) | 0.680 (3) | 0.831 (9) |
| s250, cut-off 0.05, thr 52/68 | 0.898 (1) | 0.905 (0) | 0.653 (3) | 0.859 (6) |
| L, cut-off 0.02 | 0.911 (1) | 0.912 (0) | 0.672 (6) | 0.840 (9) |
| N, cut-off 0.05 | 0.910 (1) | 0.919 (0) | 0.649 (9) | 0.849 (8) |

Round 11-12 batch (one code copy, 24 workers / 2 GPUs):

| Configuration | d1 truth | d1 5 km | HyTES held-out | YoloCA+Canyon | tuav_test | P4 |
|---|---|---|---|---|---|---|
| production | 0.869 (1) | 0.877 (0) | 0.606 (3) | 0.926 (1) | 0.917 (3) | **0.764 (1)** |
| s250 brute force (106 / 138) | 0.900 (5) | 0.913 (2) | 0.674 (6) | 0.931 (3) | 0.938 (15) | 0.744 (6) |
| s250 bf x0.85 | 0.899 (6) | 0.902 (5) | 0.648 (12) | 0.914 (4) | 0.929 (24) | 0.730 (7) |
| s250 bf x1.15 (incomplete tuav / P4) | 0.916 (2) | 0.922 (0) | 0.684 (4) | 0.942 (2) | 0.946 (5) n1335 | 0.754 (5) n276 |
| **s250 bf x1.30 (138 / 179)** | **0.920 (1)** | **0.924 (0)** | **0.683 (3)** | **0.942 (2)** | **0.950 (4)** | 0.751 (4) |
| L brute force | 0.920 (3) | 0.921 (2) | 0.659 (12) | 0.869 (7) | 0.930 (23) | 0.737 (5) |
| s250 bf, low-altitude threshold | 0.894 (7) | 0.897 (6) | 0.674 (6) | 0.931 (3) | 0.938 (15) | |
| L bf, low-altitude threshold | 0.888 (9) | 0.864 (13) | 0.659 (12) | 0.869 (7) | 0.930 (23) | |
| R11a bf, low-altitude threshold | 0.861 (14) | 0.868 (13) | 0.670 (8) | 0.892 (5) | 0.937 (19) | |
| cascade production -> s250 bf (offline) | 0.895 (5) | 0.910 (2) | 0.628 (6) | 0.936 (2) | 0.914 (11) | 0.733 (6) |

Wrong metadata (yaw 10 deg, scale 10 %): d1 / HyTES / YoloCA = production 0.722 / 0.308 / 0.628, s250 cut-off 0.05 0.737 / 0.373 / 0.648, s250 bf 0.775 / 0.417 / 0.654, L bf 0.785 / 0.406 / 0.586.
Stages on d1 (first-stage answers, s/frame): production 374, 7.23 s; s250 bf 438, 5.71 s; L bf 436, 5.66 s.
Pending (queued, not read): s250 bf x1.5 / 1.75 / 2.0, L bf x1.3 / 1.6, s250 bf + similarity position fit.

## 7. What to take from all of it

1. Best measured configuration: **s250 brute force with every inlier setting x1.30**. It beats production on d1 (+5.1 points), HyTES (+7.7), YoloCA (+1.6), tuav_test (+3.3) and wrong metadata, with as few wrong answers; it is 1.5 s per frame faster on d1. It loses 1.3 points on P4.
2. The gain comes from inference, not training: brute force on the layer-8 features recovers right matches the confidence cut-off throws away; a higher accept bar removes the extra confident wrong answers, and later stages answer the rejected frames.
3. Fine-tuning on HyTES (L, R11) raises scores on HyTES-like pairs but raises the inliers of wrong placements too; in the oracle and pipeline it does not beat s250 off HyTES. More data of the same kind is unlikely to change that; the objective or the data mix would have to.
4. RoMa: worst on d1, cautious (fewest wrong answers), 20-35x slower; not a production matcher, possibly a teacher.
5. Pair-level and oracle results predict direction for matchers, not for thresholds: the low-altitude threshold won in the oracle and lost in the pipeline; the higher bar lost offline and won in the pipeline. Thresholds must be chosen in the full pipeline.
6. d1 specifics (team decision, not applied): 1.2 deg sideways mount angle and ~6 % height scale; each worth roughly +0.01 to +0.03 on d1 and nothing elsewhere.
7. HyTES numbers are capped by its own truth (uncorrected line offsets); its absolute level (0.68) says less about the matcher than d1 or tuav_test do.
