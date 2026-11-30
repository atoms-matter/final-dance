# Fine matcher: staged plan (14 Nov 2026)

Rules for every stage: nothing is chosen on d1 (report only); no stage is anchored on one checkpoint (s250 is one baseline among several); every choice is made on dev sets with a
paired-bootstrap interval; every threshold is calibrated per variant; every GPU run is fully logged so later questions are answered on the CPU.
Background: PIPELINE_ANALYSIS_PLAN.md (how the pipeline works), METRICS_ALL.md (all numbers so far).

---

## Stage 0. Data: inventory, cleaning, ground truth, splits

Goal: one dataset where every frame has a trustworthy label, a known quality, and exactly one split; plus evaluation sets that represent the contest and its failure modes.

### 0.1 Inventory (CPU, first)
For every source, one table row per flight line: frames, real vs rendered, camera, altitude range, site, terrain, map source and gsd, flight date vs map date, truth type.
| source | known size | nature | current use |
|---|---|---|---|
| hif_merged (team build) | 94,514 frames (59,171 when hif_fine_v1 was built) | HyTES airborne thermal rendered to a UAV camera, per-frame map tile | train / val / test / bench via hif_fine_v1 (48,788 kept) |
| ideaforge_hytes_finetune source | 128,457 frames; 6,681 at 100-300 m; 79,522 on Sentinel-2 | superset of hif_merged | unused beyond hif_merged |
| Thermal-UAV | train (s250's data), tuav_val 1,425, tuav_low 1,425, tuav_test 2,350 | real thermal, Changsha, 100-300 m | s250 training; tuav_test report |
| P4 | P4_val300, P4_test300 | real thermal | report |
| d1 | 500 | organiser real thermal, Cartosat | report only, forever |
| HN120, BrazoriaTX, HytesTestBoxZA | 120 / 54 / 120 | various | mostly unused |
Why first: every later decision (what to drop, how to split, what is "hard") depends on knowing what exists. We have never had this table for the 94.5 k set.

### 0.2 Cleaning: flag, do not silently drop
Each rule becomes a column; a subset is chosen per use (training may exclude, evaluation may keep for a stratum).
- **Map usability:** NAIP everywhere; Sentinel-2 (10 m) only where the matching gsd >= ~6.7 m/px (otherwise the map is blurrier than the frame). Flag map nodata share.
- **Water / wetland share, low contrast:** flagged (were dropped). The hidden test may contain coast or flat ground; we need to know how we do there even if we do not train on it.
- **Date gap** flight vs map (seasonal change, construction): a frame can be correct and still unmatchable; we want to know which.
- **Near-duplicates:** consecutive frames overlap heavily; overlapping flight lines repeat ground. Deduplicate by footprint overlap (e.g. > 70 %) within a split, so counts are honest.
- **Geographic leakage:** two sites closer than ~10 km, or sharing a map tile, go to the same split (Rooiberg / the two South African boxes contaminated mined impostors before).
- **Broken frames / metadata:** unreadable images, impossible attitudes, heights that disagree with the terrain model.

### 0.3 Ground truth: register every flight line as a whole
Why: the raw GPS + attitude truth is several cells off (per-line offsets up to 81 m, 1 deg attitude error = 17 m at 1000 m), and today's precise labels exist only where one
matcher already succeeded (selection bias). LoFTR's own training data solved the same problem with bundle adjustment: solve all poses jointly, trust no single match.
How:
1. Observations: for every frame, correspondences frame-pixel <-> map-pixel from several independent sources (stock MINIMA-LoFTR, RoMa, CFOG model-free registration), each with
   its RANSAC inlier set. A frame may have zero, one or several sources.
2. Unknowns per flight line: map offset (east, north), attitude biases (yaw, pitch, roll), height scale, optionally a time offset (a GPS-image delay shows up as an along-track
   error proportional to speed).
3. Model: frame pose = recorded pose corrected by the line's unknowns; projecting a frame pixel through that pose onto the map (flat ground, or the terrain model where relief
   matters) must land on its matched map pixel.
4. Solve: robust least squares (Huber loss; drop matches with large residuals, iterate). Many frames per line and only 6-7 unknowns: the line is heavily over-determined, so a few
   wrong matches cannot pull it.
5. Output per frame: label homography (or pose + terrain projection), residual, and an uncertainty (from the solve's covariance and the frame's own matches).
6. Accept a line only if: residuals small, the solution is stable when half the frames are left out, and sources agree.
Check before scaling up: run it on 3-5 lines and compare with today's labels and with CFOG; a frame whose label moves a lot is inspected by eye.
Result: labels for every frame of a converged line, including frames no matcher handles (the hard ones we never trained on), and clean HyTES evaluation truth.

### 0.4 Splits
- Split by **geography**: whole site clusters (sites within ~10 km, or sharing map tiles, are one cluster).
- **Stratify** clusters so each split covers: altitude bands (100-300, 300-1000, 1000-2000, 2000-3000 m), terrain (repetitive agriculture, urban, desert, mountain / relief,
  low contrast), map source (NAIP / S2 / other), real vs rendered.
- Splits:
  | split | content | used for |
  |---|---|---|
  | train | most hif_merged clusters + Thermal-UAV train (+ synthetic pairs, stage 5) | training only |
  | dev-A (calibration) | ~half the dev clusters of hif_merged + bench flights + tuav_val half + P4_val half | fitting thresholds, the accept model |
  | dev-B (selection) | the other dev clusters / halves | choosing between variants |
  | test (locked) | hif_merged clusters never looked at | once, at the end |
  | report | d1, d1 5 km, tuav_test, P4_test300, YoloCA + CanyonLands | reported, never used to choose |
  Why dev is split in two: when a model or a threshold is FITTED on a set, its score on that set is optimistic. Fit on A, choose on B, and the choice is honest. (Alternative
  when data is short: cross-validation by cluster.)
- Bench flights were used to choose the LoFTR cut-off before, so they are no longer clean test data: they move to dev.
- Thermal-UAV check: if s250 was selected on the same flights as tuav_val, tuav_val is in-sample for s250; mark it and compare s250 on it with care.
- Named hard subsets inside dev and test: repetitive ground, 150-500 m, low contrast, relief, S2-only. Every result is broken down by them.

### 0.5 Evaluation sets in two forms
- **Pipeline sets** (metadata.csv + images + map in the eval layout, as the existing HyTES flight sets): dev-A / dev-B / test flights from hif_merged; sized so a full dev run
  takes ~20-30 min on 2 GPUs (~3,000 frames; 1,750 frames took ~10 min).
- **Pair sets** (fixed pickled pairs, fast): positives drawn from ALL labelled frames (not only matchable ones), impostors of three kinds: random, near-shift (one window
  beside), retrieval-mined (what the coarse stage actually proposes). Scored with contest bands.

### 0.6 Deliverables and checks
Manifest (one row per frame: split, cluster, flags, label, label uncertainty, sources); label QA report (agreement between sources, residuals by line); leakage report (minimum
distance between splits); counts per split x stratum.

---

## Stage 1. Measurement tools (CPU)

| tool | what | why |
|---|---|---|
| contest scorer everywhere | 10 / 6 / 3 / 0 / -20 at pair level too | my pair-level points counted 2-8 sigma as -20 |
| paired bootstrap | per-frame point differences of two configs on the same frames, resampled; 95 % interval | 0.01 on 565 frames is easily noise; pairing cancels frame difficulty |
| exhaustive logging mode | every stage for every frame (no stop at the first accept), every window and candidate logged (log_shadow, LOG_WINDOWS) | logs then contain what the pipeline WOULD have answered under any rule |
| replay simulator | re-runs the decision logic (thresholds, early exit, window agreement, accept model) on the logs, incl. the time budget from logged seconds | one GPU run per matcher replaces dozens of threshold sweeps; offline estimates misled before because rejected frames' later stages were never run |
| proxy check | rank correlation between pair-level scores and pipeline dev scores over existing checkpoints (stock, s250, G, L, N, R11a, F1, F2) | decides how far cheap pair-level screening can be trusted for training; it misled us twice |
Replay limit: changes to what LoFTR sees (masking, re-centred windows, canvas size) need new matching and their own run.

---

## Stage 2. Baselines, several, measured the same way (GPU, exhaustive logs on dev)

Matchers: stock MINIMA-LoFTR, s250, L, MINIMA-RoMa (reference), and (if obtainable) Efficient LoFTR and XoFTR stock weights.
Why several: s250 is where we are, not where we have to stay; each baseline shows a different trade-off, and later training starts from more than one of them.
Questions answered from the logs, per matcher and per stratum:
1. How often is the true footprint split across windows, and how many inliers does the truth lose to it (by height band)?
2. How often does early exit end a crop on a wrong window?
3. Share of matches on the rotation fill (match dump on a subset).
4. Which relational features separate right from wrong answers?
5. Per-stratum points: where each matcher loses.
Decision: which mechanics problems are big enough to fix (stage 3), which strata to target in training (stage 5).

---

## Stage 3. Pipeline mechanics (matcher-agnostic)

Candidates, kept only if stage 2 shows the problem is real:
| change | fixes | needs a new run? |
|---|---|---|
| mask the rotation fill in matching | junk mutual NNs | yes |
| scale every inlier setting with the matcher (accept, fallback, centre, early exit, two_pass_min, verify T, rot_override, revoke) | late stages misbehaving at brute-force scale | no (replay) |
| window agreement sum | split footprint loses evidence | no (replay from window logs) |
| early exit only after all windows | look-alike window ends the scan | no (replay) |
| re-centre every accepted candidate (extend two_pass) | split evidence + extrapolated position | yes |
| no query cropping (match_canvas fit) | frame edges cut off | yes; time on Orin |
| pooled RANSAC | split evidence (riskier) | partly |
Each variant: thresholds calibrated on dev-A by replay, compared on dev-B with bootstrap, one change at a time against the same reference.

---

## Stage 4. Decision layer

Relational accept model: logistic regression on candidate-set features (best vs best elsewhere, agreement across windows / candidates / gsd retry, homography scale vs metadata
height, inlier spread). Fitted on dev-A logs, chosen on dev-B, confirmed by one pipeline run.
Why logistic and small: few parameters cannot memorise dev; the weights are readable. A learned head inside the network comes later (stage 6).

---

## Stage 5. Training: a real search, not a tweak of s250

What was wrong before: 1,000-2,000 steps on ~3,600 HyTES positives selected by LoFTR itself; pairs without the pipeline's window mechanics; selection at pair level; one init
family; backbone frozen.
Design:
- **Inits (several):** stock MINIMA (most general, no thermal bias), s250, and alternative architectures from stage 6 when ready. s250 is one arm, not the anchor.
- **Data:** stage-0 labels for all of hif_merged train + Thermal-UAV train + synthetic pairs (map rendered as thermal-like: random polarity, blur, noise, perspective; exact
  ground truth by construction, as MINIMA's own data engine). Sampling balanced by stratum, with extra weight on the hard strata.
- **Pairs rendered through the pipeline's crop / window code**, so training sees split footprints, fill and partial overlap as inference does.
- **Negatives:** random, near-shift, period-shifted, retrieval-mined (re-mined with the current model every few thousand steps).
- **Losses:** LoFTR's loss (kept: replacing it did not help) + period contrast (shifted copies in the same window must score below the true cell) + optional pull toward the init
  (L2-SP) as a factor, not a default.
- **Trainable parts:** coarse transformer; + backbone last stage (BatchNorm frozen); + full backbone as a separate arm.
- **Length:** ~10-30 k steps with warmup + cosine decay and weight averaging (EMA); far more data than before makes longer training meaningful.
- **Screening:** short runs ranked by the validated proxy (stage 1); the top few go to pipeline dev with replay-calibrated thresholds; one change per arm.
- WiSE-FT (weight blends between an init and its fine-tuned model) is a cheap check for any (init, fine-tuned) pair, not specific to s250.

---

## Stage 6. Architecture (needs the stage-5 training pipeline)

| idea | what changes | why it could help here | cost |
|---|---|---|---|
| full softmax attention | coarse transformer attention exact instead of linear (kernel) approximation | sharp, peaky attention to the one right cell among look-alikes | ~4,800 tokens: fine with fused attention on A100; check Orin |
| relative position encoding (2-D RoPE) | attention depends on relative offsets, not absolute positions | the layout around a cell ("road 3 cells left of a field corner") becomes a feature; periodic copies differ in their surroundings | small |
| finer coarse grid / learned refinement | 1/4 grid, or 1/8 matching + a learned 1/4 refinement of matched cells | position precision (the +6 band), more cells on small footprints | 4x tokens or a small extra head |
| modality-specific stem | separate first ResNet stages for thermal and map, shared later stages | heat polarity and blur differ from PAN texture; a shared stem must compromise | small, needs training |
| polarity-invariant input | gradient-orientation channels (as CFOG) or both polarities | roads / fields can be bright or dark in thermal | small |
| learned consensus (outlier-rejection network) | a small network over all putative matches (positions + features) predicting inliers and a placement confidence | learns what consistent placement looks like, incl. periodic ambiguity, instead of RANSAC's count | small; trained with labels |
| learned accept head | the stage-4 features inside the model | end-to-end decision | small |
| Efficient LoFTR | aggregated attention on fewer tokens, two-stage refinement | faster and more accurate than LoFTR on public benchmarks; speed headroom for the rest | swap matcher |
| XoFTR | LoFTR variant designed for visible-thermal matching | built for our modality gap | swap matcher |
| multi-frame evidence | combine consecutive frames (a short mosaic or a joint decision) | a larger footprint contains non-repeating structure; defeats look-alikes | needs the contest to allow using earlier frames |

---

## Stage 7. Final choice and report
Choose on dev-B; run once on the locked test; report everything (incl. d1, tuav_test, P4, YoloCA) with intervals and per-stratum tables; Orin timing for the chosen config.
The d1 camera calibration (boresight, height scale) stays a separate decision, applied or not, never mixed into matcher comparisons.
