# Stage 1 report: measurement tools (15 Nov 2026)

Plan: STAGE1_PLAN.md. Rule for this stage (user, 15 Nov): test only what genuinely needs testing, keep GPUs busy.

## Summary (filled in as results arrive)
- **Exhaustive log**: built and checked. Answers with logging on are identical to the reference run (60 / 60 frames on 3 sets).
- **Replay**: validated. Own config 2,585 / 2,585 frames; a config it was NOT logged with (bars x1.00) vs the real x1.00 run: 2,584 / 2,585.
- **Loss breakdown (15 sets)**: the matcher not finding high-altitude HyTES scenes is the main loss (0.118 per frame), then position
  (0.045), bars (0.028), coarse misses (0.019), wrong answers (0.009); the decision layer loses 0.
- **Proxy check**: the dev-pair score ranks checkpoints like the HyTES pipeline (Spearman +0.79, CI +0.34..+0.97) but NOT like the
  real-thermal pipeline (-0.21, CI -0.64..+0.41). Pair screening can choose among HyTES directions only; anything aimed at
  real thermal must be judged on tuav / P4.

## What was built
| file | what |
|---|---|
| repo_bench `nadirx/fine.py` `FineChain.exhaustive` | pipeline cfg `exhaustive` (default off). Runs AFTER the frame's answer and its clock (`pipeline.py`, after `t_total`), so it cannot change an answer or its timing. Logs every window of: grid at the matching gsd (all ranks), grid at the gsd_retry gsd (top 5), the centre window (ranks 1-20), the two-pass crop of the 2 strongest valid top-5 candidates, and verify z of each candidate's strongest and early-exit windows. Per window: index, inliers, validity (homography_ok + gate_ok exactly as the chain tests it), would-be position, seconds, H. Restores the state that carries over between frames (last_candidate_s). |
| repo_bench `nadirx/pipeline.py` | the hook (4 lines, guarded) |
| repo_bench `fine_bs/scripts/match_minima.py` | LOG_WINDOWS entries get a 4th field, the window's finish time (LOG_WINDOWS is off in normal runs) |
| arm `hif_s250_bf_x130_exh` | the current default (s250 brute force, bars x1.30) + exhaustive |
| `ft_code/replay.py` | the chain's decision rules on the logs: top 5 -> two-pass -> gsd retry -> fallback 6-30 -> centre 1-20 -> verify -> coarse last-answer rule; early exit by window order; thr_of incl. the low-altitude factor; deadline from logged seconds. `--set-cfg key=value` changes any rule, `--fold A/B`, `--validate`. Refuses settings it does not model. |
| `ft_code/exh_check.py` | check 2: answers of a logging run vs the reference run, frame by frame |
| `ft_code/stage1_loss.py` | loss classes per set / height band |
| `ft_code/stage1_proxy.py` | pair-vs-pipeline rank correlation |
Backups of the three repo_bench files: `*.bak_stage1`.

## Checks
1. **Flag off = unchanged** (plan check 1): not run as a separate GPU job. The normal path's only code change is a timestamp inside
   `if LOG_WINDOWS` (off) and one attribute store; check 2 executes the identical normal path, so it covers this.
2. **Logging does not change answers**: smoke (MeteorCrater_tc, AgulhasBox5ZA 121336, tuav_val; 20 frames each): 60 / 60 identical to
   sv_s250bf_x130 (status, reason, points, error to 1 cm). Full dev: pending.
3. **Cost**: 13-20 s per frame of logging (about 145 windows instead of about 10), half of it CPU (verify z); one GPU with 12 workers.
   Full dev (4,010 frames) in 3 one-GPU jobs.
Smoke bug found and fixed: the verify step built a set of lists (TypeError, caught by the hook's guard; nothing else affected).

## Replay validation
Smoke: 60 / 60 frames same answer and points (0.7550 both). The 12 "differences" first reported were only the label of unanswered frames
(coarse_guess / flat_guard vs fallback_guess from the post-fine search; 0 points either way). The comparison now treats them as equal.
Full dev: pending. Counterfactual check: replay at bars x1.00 vs the real x1.00 run (sv_s250bf): pending.

## Proxy check (1.4)
13 checkpoints with both a dev-pair score (homography fit, cross-fold 1 % impostor bar) and a full dev pipeline run at bars x1.30:
| checkpoint | pair pts/pair | pipeline HyTES | pipeline real | all |
|---|---|---|---|---|
| s250 (ref) | 8.139 | 0.7729 | 0.8914 | 0.8239 |
| N6 | 8.667 | 0.7822 | 0.9061 | 0.8355 |
| N8 | 8.287 | 0.7807 | 0.9012 | 0.8326 |
| N12 | 8.781 | 0.7857 | 0.9009 | 0.8353 |
| N13 | 8.621 | 0.7845 | 0.9073 | 0.8373 |
| N17 | 8.580 | 0.7861 | 0.8780 | 0.8256 |
| soup N68 | 8.518 | 0.7793 | 0.9012 | 0.8317 |
| soup N6814 | 8.535 | 0.7833 | 0.9077 | 0.8368 |
| soup N1315 | 8.548 | 0.7850 | 0.9052 | 0.8367 |
| soup N1216 | 8.614 | 0.7885 | 0.9013 | 0.8371 |
| soup N7 | 8.835 | 0.7925 | 0.8781 | 0.8293 |
| soup N79 | 8.703 | 0.7905 | 0.8762 | 0.8273 |
| soup L23x6 | 8.577 | 0.7810 | 0.8953 | 0.8301 |
Spearman, bootstrap over checkpoints: HyTES **+0.79** [+0.34, +0.97]; real **-0.21** [-0.64, +0.41]; all +0.10 [-0.52, +0.65].
Reading: the pair set is HyTES only, so it measures HyTES. The checkpoints that gain most on pairs (whole-backbone N7 / N79, N17 at 85 %
HyTES) are exactly the ones that lose on real thermal. **Rule from here: no checkpoint is pre-selected on pairs alone; a real-thermal
check (tuav / P4) is part of any screening.**

## tuav_val added (all 16 dev sets, 4,010 frames)
- Logging vs reference: 1,416 / 1,425 identical; replay own config 1,425 / 1,425; counterfactual x1.00 vs the real x1.00 run 1,419 / 1,425
  (0.8694 vs 0.8687); the misses are frames at 25-27 s (deadline + unlogged crop waits).
- Loss, all 16 sets (score 0.8245, ceiling 0.9071): never matched 0.077, position 0.042, rejected 0.022, **wrong 0.021**, coarse miss 0.013,
  decision 0.001.
- **tuav_val has a different problem from HyTES**: never matched 0.002, but wrong answers 0.042 (20 frames, all accepted in the top-5 stage,
  18 of them on village5) and position 0.038. The truth is offered (median nearest spot 4 m) and the matcher accepts a wrong place in the
  crop: a look-alike / repetitive-texture accept problem, i.e. Stage 4 (relational accept model), not matching.

## Stage 2 questions 1-2 and Stage 3 window mechanics, by replay (15 sets, 2,585 frames; bar scale tuned on one fold, scored on the other)
- Q2 early exit stopping on a wrong window (valid, > 8 sigma, while another window of the crop is within 2 sigma): 4 frames of 2,585.
  No early exit: +0.0006 +- 0.006 (B), +0.0016 +- 0.003 (A). Nothing to win; rejected.
- Q1 split footprint: almost every correct crop has 2+ correct windows (sum of agreeing correct windows = 2.3-2.5 x the best one; the
  windows overlap, so the same matches are counted repeatedly). 186 frames have the best correct window under the bar while the sum clears it.
- Window agreement sum (windows within k sigma of the best, k = 0.5 / 1 / 2): -0.002 to -0.010 after re-tuning the bar (impostor sums grow too).
  Rejected.
- Pooled RANSAC (one fit over all windows' matches, duplicates removed: the clean form of the same idea): needs matches, so the logger now
  fits and logs the pooled RANSAC per candidate (with crop times); smoke queued, then a full logging run.
- Canvas fit (whole query on the matching canvas instead of a 640 x 480 crop): the matching query is about 563 x 571 px at every height, so
  its top / bottom are cut on 80 % of frames. Needs new matching: full-dev pipeline run at x1.30 queued (s3_fit_x130).

## Stage 4 first result: relational veto (replay, CPU; ft_code/stage4_accept.py)
Logistic model (10 features from the logs, no truth: inliers / bar, best rival placement > 4 sigma away / inliers, other candidates agreeing
within 2 sigma, agreeing windows in the answer's crop, homography scale, gsd-retry agreement, stage, altitude) on the chain's answer; a vetoed
answer falls back to the coarse decision. Fitted and its threshold (and bar scale) chosen on one fold, scored on the other:
| tuned on -> scored on | change | wrong answers | by group |
|---|---|---|---|
| A -> B | **+0.0126 +- 0.0095** | 21 -> 4 | tuav (village5) +0.035, HyTES +0.004, P4 -0.004 |
| B -> A | +0.0010 +- 0.0036 | 7 -> 4 | tuav -0.001, HyTES +0.003, P4 0 |
Both directions positive and both remove most wrong answers; a veto can only drop answers, so it cannot add false accepts. Stable signs: a
strong rival elsewhere lowers P(right), agreement from other candidates raises it; other weights move between folds (few wrong answers to fit).
**Caveat found and tested:** those features used windows the timed chain never runs (all ranks, no early exit). Deployable versions:
| features from | A -> B | B -> A |
|---|---|---|
| all logged windows (not deployable) | +0.0126 +- 0.0095, wrong 21 -> 4 | +0.0010 +- 0.0036, wrong 7 -> 4 |
| only what the chain has matched when it answers | -0.0049 +- 0.0082, wrong 21 -> 20 | +0.0034 +- 0.0049, wrong 7 -> 2 |
| + the top-5 crops scanned to the end (no early exit on top 5) | **+0.0087 +- 0.0088, wrong 21 -> 7 (tuav +0.027)** | +0.0014 +- 0.0052, wrong 7 -> 2 |
So the evidence that catches the village5 look-alikes is in the windows early exit skips. The deployable lead is "scan the top-5 crops fully,
then the relational veto". Still to do before adoption: fix the feature set, fit on A+B, implement in the engine, confirm with one real
pipeline run (timing on the deadline-bound sets) and the truth-masked impostor run.

### Final fit and the early-exit finding (all 16 sets)
- Fit on all dev answers, threshold tau chosen out-of-fold (each fold's model scores the other fold): tau 0.55. Out-of-fold: 0.8292 without the
  model -> 0.8319 with it, wrong answers 23 -> 17. Saved: stage1/accept_model.json (strongest weights: rival ratio -1.61, log altitude +0.85,
  inliers / bar +0.69, agreeing windows in the crop +0.62).
- The "without model" number already includes the full top-5 scan, which on its own moves 0.8245 -> 0.8292. Checked as a plain config:
  early_exit 0 everywhere, bars unchanged: tuav +0.0102 (wrong -4), HyTES +0.0025 (-1), P4 -0.0053. (Re-tuning the bar scale per fold is
  unstable: 0.90 / 1.75, the latter -0.031; bars stay x1.30.) Time: +0.9 s per frame on tuav (A100), no frame over 27 s.
- Confirmation queued: real pipeline run with early_exit 0 (s3_ne_x130). The engine version of the veto is written only if that confirms.

## Re-plan (15 Nov evening; ~/.claude/plans/composed-knitting-kurzweil.md) and what has run since
- Queue replaced (max 4 GPUs): s3_fit (unlogged, fixed bars), s3_ne (replay already validated) and exh2 (pool on the old canvas) cancelled.
  Queued instead: exh3_fit (canvas fit + pooled fit + crop times, exhaustive, 3 frame-interleaved shards of all 16 sets, K=16) and step B
  (stock / N6814 soup / RoMa exhaustive on the 308 never-matched frames + 300 random).
- Found before launch: the logger called the matcher without the fit canvas (the engine sets it inside candidate()); fixed (two-pass keeps
  640 x 480, as second_pass).
- Position (CPU): answer = median of agreeing windows: HyTES +0.008 (71 better / 33 worse), tuav +0.001, P4 -0.007; goes to the fold test.
  Systematic per-set offsets: KirunaSE mean error 0.92 sigma (spread 0.4), ImperialCA 0.32 sigma, both sets whose truth stage 0 left raw
  (inconsistent line shifts): most of KirunaSE's 0.22 "position" loss is a truth / georeference offset, not the matcher. Position work is not
  judged on those sets.
- Stage 0: test-set maps fixed (27 mt_ test / val sets -> *_s0 with their own fine working copy; preprocessing happens at stage 7).
- Stage 4 engine: cfg accept_model in ir_engine._pass (windows of every matched candidate collected via LOG_WINDOWS, veto -> no_match +
  revoke, pre-veto answer logged). Parity with stage4_accept.py on all 3,539 answered dev frames: features equal (max diff 5e-5), 16 vetoes,
  decisions 3,539 / 3,539 equal. Model refitted for the confirmation config (early_exit 0 everywhere): stage1/accept_model_ne.json, tau 0.55.
  Arm hif_s250_bf_x130_ne_am ready; confirmation + truth-masked impostor runs (new and baseline) wait for a free GPU.

- Step B, CPU part (instead of a visual sheet): the stage-0 CFOG truth measurement (model-free, same gsd) per frame, joined to the loss
  classes on the four high-altitude sets. Frames scoring +10: CFOG peak clear (top / second >= 1.2) on 81 % (339 / 417). Never-matched: clear on
  39 % (119 / 302), clear AND within 100 m of the corrected truth line on 22 % (66). So about a fifth of the never-matched frames are cleanly
  registrable without learned weights (LoFTR's weights are the limit: a training target); about 60 % are unclear even for CFOG (scene content /
  7 m/px input: training alone will not recover them). Training upside on this class is therefore about 0.02-0.03 per frame, not 0.077.
  The GPU part (stock / soup / RoMa on these frames) is queued.

- Stage 5 screening subset (instead of the pair proxy, which does not predict real thermal), validated on the 13 checkpoints with full-dev runs
  (gate fixed beforehand: Spearman >= 0.8 with the full-dev score):
  | subset | frames | Spearman vs full dev | per group (tuav / P4 / >=1500 m / other) |
  |---|---|---|---|
  | x1 | 800 | 0.71 [0.21, 0.96]: fails | 0.77 / 0.42 / 0.11 / 0.76 |
  | **x2** | **1,600** | **0.88 [0.59, 0.98]: passes** | 0.92 / 0.84 / 0.87 / 0.88 |
  | x3 | 2,400 | 0.95 [0.76, 1.00] | 0.95 / 1.00 / 0.96 / 0.63 |
  Chosen: x2 (stage5/screen_subset_x2.txt), a plain pipeline run of about 16 min on one GPU per checkpoint (40 % of full dev). The checkpoints
  differ by only 0.013, so screening can rank big effects, not +0.005 ones; finalists still get full dev.

- Position from several windows, fold test (only windows the chain ran): median of agreeing windows >= 30 inliers +0.0007 +- 0.0025 (B) /
  -0.0008 +- 0.0041 (A); >= 80 inliers ~0. **Rejected.** (The earlier +0.008 on HyTES used windows the chain never runs.) The remaining position
  loss is truth offsets on raw-truth sets (KirunaSE, ImperialCA) plus matcher precision: a Stage 6 item (finer refinement), not mechanics.
- Rescue (accept below the bar when the model is confident; the "rejected" 0.022 class): deferred. The veto model is fitted on answers above the
  bar, so using it below the bar is extrapolation; it needs its own fit on below-bar candidates plus impostor runs, for at most 0.022 (correct
  windows sit at 0.59 of the bar, median). Revisit after the step D confirmation.

- GPU limit lowered to 2 (user, 15 Nov ~20:00): jobs go through a gate (scratchpad gpuq.sh) that keeps <= 2 alive. GPU-utilisation finding on
  exh3_fit shards 0 / 1: all workers of a job walk the sets in the same order, so they sit on a CPU-heavy high-altitude set together (GPU ~65 %
  average, dips to 28 %). Fix for every later run: ft_code/bench2.sbatch / pipe2.sbatch (worker j starts at set j).
- **Canvas fit, preliminary (shards 0 + 1 = 2,674 of 4,010 frames, same bars x1.30, not yet re-calibrated, paired with the current-canvas logs):**
  | group | n | canvas fit | current | diff | wrong |
  |---|---|---|---|---|---|
  | tuav | 950 | 0.9299 | 0.8936 | **+0.036 +- 0.022** | 8 vs 15 |
  | P4 | 200 | 0.8470 | 0.8375 | +0.010 +- 0.008 | 0 vs 0 |
  | HyTES < 1500 m | 1,101 | 0.8763 | 0.8690 | +0.007 +- 0.008 | 2 vs 3 |
  | HyTES >= 1500 m | 423 | 0.5246 | 0.5251 | -0.001 +- 0.017 | 1 vs 1 |
  Replay of its own config: 2,672 / 2,674 (one frame hit a CUDA out-of-memory in the timed pass: 16 workers with the larger canvas fill the
  80 GB card; one two-pass / gsd-retry order difference). Positive everywhere except high altitude (unchanged). Final numbers, bar
  calibration, pool and early exit on the full 4,010 frames when shard 2 lands. To check before adoption: memory / time of the larger canvas
  (Orin; TensorRT plan is fixed at 640 x 480).

## Plan v3 audit (PLAN_V3.md) and E2 position analysis (CPU, existing logs; CanyonLands and the raw-truth sets left out)
- Audit: s250 was trained on the CanyonLands dev flight and selected on YoloCA -> decisions on "clean dev"; locked test sites are not in its
  training; coarse top-1 is > 8 sigma off on 271 / 276 high-altitude frames without a fine answer and lowering the coarse-answer z loses in every
  group (closed); tuav wrong answers are real look-alikes (60-1,000 m off, 160-600 inliers).
- **E2 position, answered frames within 8 sigma:**
  | group | n | ray (current) median error | share > 1 sigma | PnP median error | what the error depends on |
  |---|---|---|---|---|---|
  | tuav | 1,378 | 0.35 sigma | 0.08 | 5.7 sigma | inliers (weakest quartile 0.18 > 1 sigma, strongest 0.00); along-heading bias +0.31 sigma |
  | HyTES | 1,253 | 0.37 sigma | 0.09 | 5.4 sigma | inliers (0.20 -> 0.01); 500-1000 m worst (0.17) |
  | P4 | 297 | 0.80 sigma | 0.34 | 2.2 sigma | nothing: flat over altitude, tilt and inliers (0.30-0.39 in every quartile) |
  Reading: PnP is far worse than the ray position everywhere (closed). On tuav and HyTES the position error comes with weak matches, so it follows
  matcher quality (training / finer refinement), not the position step. On P4 the error is the same for strong and weak matches, so it is a
  property of the set (its synthetic attitude / height metadata), not something the matcher or the position rule can remove: P4's 0.14
  "position" loss is not a target. The tuav along-heading bias (+0.31 sigma, about 2.6 m) is camera / dataset specific, like the d1 boresight:
  not mixed into matcher decisions.

## Autonomous run, 15 Nov night (PLAN_V3.md incl. the coverage check against PLAN_STAGES.md)
- **Audit correction:** s250 = MINIMA + 250 steps on Thermal-UAV; it was NOT trained on CanyonLands (that list belongs to the later HyTES
  fine-tunes L / G). CanyonLands stays in dev. Real issue: tuav_val is city1 474 + village5 583 + city7 367, and village5 / city7 are areas s250
  trained on (STAGE0_REPORT says "city1 only"): tuav reported as city1 (clean) and v5 + c7 separately.
- **Unscaled late-stage settings (replay):** verify T 20 -> 80: +0.0014 (A) / +0.0010 (B), removes all 3 wrong verify answers -> in the bundle.
  two_pass_min: no effect (two-pass answers 3 of 4,010 frames; switching it off changes nothing). gsd retry off: -0.012 / -0.003 (kept);
  centre off: -0.003 / -0.001 (kept).
- **Logger bug found by tracing the one replay mismatch on the fit logs:** the engine's match cache key had no canvas size, so in the logging
  pass under canvas fit a two-pass call (640 x 480) on a crop equal to the whole crop got the cached fit-canvas result. Affects only two-pass
  entries of exh3_fit (two-pass answers ~3 frames). Fixed: canvas in the cache key.
- **E1 preliminary (2,674 of 4,010 frames; e1_bundle.py; primary = mean of group means):**
  | bundle | primary | HyTES | P4 | tuav city1 | tuav v5+c7 | wrong |
  |---|---|---|---|---|---|---|
  | current + early exit off + verify T 80 | +0.004 +- 0.005 | +0.003 | -0.001 | 0.000 | +0.014 | -4 |
  | canvas fit | +0.017 +- 0.008 | +0.005 | +0.010 | +0.013 | +0.048 | -8 |
  | **canvas fit + early exit off + verify T 80** | **+0.0185 +- 0.009** | +0.007 | +0.009 | +0.013 | +0.053 | -10 |
  | canvas fit + pooled RANSAC (1.0 / 1.5 x bar) | -0.028 / -0.006 | -0.11 / -0.05 | 0 | +0.015 / +0.013 | +0.04 | +65 / +23 |
  Pooled RANSAC is rejected (also with re-tuned bars: -0.009 / +0.003): one fit over all windows' matches raises wrong placements on HyTES.
  Re-tuning the bar scale on the other fold picks 1.00 (once 1.30): bars stay x1.30. Final on all frames when shard 2 lands.
- **Re-centre every accepted candidate (replay; the logged tight-crop re-match of the answer's crop):** tuav +0.000, P4 +0.002, HyTES +0.001
  (28 frames better, 25 worse). **Rejected**, no GPU run needed.
- Fill mask: engine code (cfg fill_mask; matches on the query's rotation fill dropped before RANSAC) + a counter of matches on the fill in the
  exhaustive log (Stage 2 question 3); unit-tested on a staged copy. Run queued: canvas fit + mask, exhaustive, 1,600-frame subset.
- Queue (2-GPU gate): truth-masked impostor baseline (needed for every accept decision), then the fill-mask subset run.
- E3 preparation: replay clock scale (time_scale). Our logged seconds come from 12-16 workers sharing one A100 (each ~6-8 % of it); the
  earlier Orin note says a real NX is ~2.3x slower than "MPS 5 %", so the gate will be run at x2 and x3 as a range, not one number.

## "Why" checks on the results (user request, 15 Nov night): mechanism before decision
- **Pooled RANSAC: why does an intuitive idea fail?** (fit shards 0 + 1, 13,370 top-5 crops)
  1. My first test was mis-scaled (my error): a pooled fit counts ~2x a single window's inliers (HyTES correct placements median 1,525 vs 757;
     wrong placements p99 329 vs 168), and I had set its threshold at 1.0-1.5x the single-window bar. Hence the "+65 wrong".
  2. Fair re-test, thresholds on the pooled scale (2.5 / 3 / 4 / 6 x bar): primary +0.011 / +0.013 / +0.015 / +0.017 vs +0.017 without pooling.
     It only approaches "no pooling" as the threshold rises (pooling used less). Never better. **Rejected, now for the right reason.**
  3. Mechanism: the separation does not improve (correct p10 / wrong p99: best window 1.34 -> pooled 1.32 on HyTES, 1.36 -> 1.23 on tuav).
     The frame is not really split: each window holds the whole query; only the MAP crop is tiled, with overlapping windows, and the footprint
     usually lies inside one of them. Pooling then adds (a) the same matches again from overlapping windows and (b) the matches of windows that
     do not contain the frame, which under brute-force matching are all outliers. On tuav (9-12 windows per crop) that flood makes the pooled
     fit worse than the best window: in 666 crops the best window is right and the pooled fit is not (the reverse: 13).
     Same reason the window-agreement sum did nothing.
- **Canvas fit: is it more context, or just more inliers at the same bar (a hidden lower bar)?** More context. tuav: correct placements'
  inliers median 588 -> 931 (p10 241 -> 358) while wrong placements stay (p99 252 -> 263): correct p10 / wrong p99 0.96 -> 1.36. HyTES: 1.34 -> 1.34
  (no change), P4 4.1 -> 5.2. Why tuav and not HyTES: the valid (non-fill) share of the matching query is 0.94 on tuav but 0.60 on HyTES and
  0.62 on P4. On tuav the rows the 480-px canvas cut off were real image; on HyTES / P4 they were mostly rotation fill.
  Consequence: 40 % of every HyTES / P4 query is fill, so the fill-mask test (queued) is aimed at exactly those groups.
- **Step B, stock MINIMA on the 308 frames s250 never matches:** a valid window within 2 sigma on 17 (6 %), none with >= 100 inliers
  (random other frames: 95 %). Stock cannot place them either. Soup and RoMa running.

## Decision audit (15 Nov night, after the mis-scaled pooled test): every accept / reject so far, re-checked for scale and mechanism
| decision | re-check | holds? |
|---|---|---|
| pooled RANSAC rejected | re-run with thresholds on the pooled scale (2.5-6 x bar); mechanism found | yes, for a different reason than first reported |
| window-agreement sum rejected | scale check: the sum separates crops slightly better (correct p10 / wrong p99: tuav 0.79 -> 0.90, HyTES 1.36 -> 1.49), which contradicted "does nothing"; so re-run at fixed grid-bar scales 1.0-1.5 (centre bar kept), against the no-early-exit reference: primary -0.007 to +0.001, HyTES negative at every scale, wrong answers +0 to +16 | yes (crop-level separation does not carry to the frame decision) |
| canvas fit adopted (preliminary) | inlier scale of correct vs wrong placements on both canvases; fill fraction explains tuav vs HyTES | yes; final numbers pending the last shard |
| early exit off | bars fixed, both folds, per group | yes (+0.010 tuav, +0.003 HyTES, -0.005 P4) |
| verify T 80 | both folds, removes the 3 wrong verify answers | yes |
| median position, re-centre rejected | no threshold involved; equal numbers of frames better and worse | yes |
| PnP position rejected | PnP median error 5.4-5.7 sigma vs 0.35; consistent with the code's own note (planar PnP ill-conditioned near nadir) | yes; not independently re-derived |
| lower coarse-answer threshold rejected | per group and fold, wrong answers counted | yes |
| veto | threshold out-of-fold; engine = replay on 3,539 frames; model is stale for the new canvas | to refit |
| "s250 trained on CanyonLands" | wrong, corrected (PLAN_V3 A1) | corrected |
Rule from now on (also saved to memory): scale check + mechanism before any accept / reject; a surprising result is a suspected test bug first.

## E1 / E3 / step B / veto, final (all 4,010 dev frames, 15 Nov ~22:45)
- **E1 bundle (primary = mean of tuav / P4 / HyTES group means; vs current canvas, logged config, 28 wrong):**
  | bundle | primary | HyTES | P4 | tuav city1 | tuav v5+c7 | wrong |
  |---|---|---|---|---|---|---|
  | **canvas fit** | **+0.0130 +- 0.0067** | +0.006 | +0.006 | +0.010 | +0.036 | -12 |
  | + early exit off + verify T80 | +0.0134 +- 0.0076 | +0.008 | -0.001 | +0.010 | +0.045 | -16 |
  Increments checked paired on the fit logs: early exit off +0.0002 +- 0.0043 (45 frames swap across the 1-sigma band edge, 23 / 22, plus 3
  wrong -> +10); verify T80: 2 frames change (one -20 -> 0, one 6 -> 0). Neither meets the rule (CI above 0): **bundle = canvas fit alone.**
  Re-tuning the bar scale on the other fold picks 1.00 (once 1.30): bars stay x1.30.
- **E3 Orin gate:** the canvas-fit logs were timed under heavier load (16 vs 12 workers): the coarse stage, identical work in both, ran
  1.45-1.72x slower; per-window time 1.35-2.34x, i.e. ~1.36x for the larger canvas itself on tuav. With that load divided out, the gain at a clock
  x1 / x2 / x3 is +0.0133 / +0.0144 / +0.0144 (without the correction x3 gave +0.007: contention, not canvas). **Passes.** Real Orin timing of
  the larger canvas (and the TensorRT plan, fixed at 640 x 480) is still to measure on the board.
- **Veto refit on the new canvas:** 10 features: +0.0003 +- 0.0011 (4 answers vetoed, 1 wrong); 3 features: no veto at all. Scale check: the 12
  remaining wrong answers get P(right) 0.27-1.00 (10 of 12 above 0.89), the same as right answers. Canvas fit already removed the look-alikes the
  veto caught (wrong 28 -> 16 with the veto's old config; 12 now). **Veto dropped.** (Engine code stays, off by default.)
- **Step B closed:** stock places 6 % of the 308 never-matched frames (none >= 100 inliers), N6814 soup 11 % (3 above the bar); RoMa, by the
  existing dev-pair results, is weaker than s250 in every band (500-1000 m 0.24 vs 0.65 correct; 2500-3000 m 0.57 vs 0.77), so its GPU run
  (which failed on a weights path) is not repeated. No matcher reaches the 30 % rule: no high-altitude training arm; the CFOG-clear ~22 % of
  those frames are the only training target there, and input-side changes (Stage 6) come first for that class.
- GPU now: impostor baseline (full dev, MASK 1000), fill-mask + canvas-fit exhaustive on the 1,600-frame subset; queued: canvas-fit
  confirmation run and its impostor run.
- **Impostor baseline (imp_base, MASK 1000, 4,010 frames), with a test problem found first:** 1,469 frames "accepted" with the truth masked,
  97 % on CanyonLands. Scale check: on the HyTES / P4 sets those answers are 3-30 m from the truth (median). Mechanism: the mask drops coarse
  tiles within 1,000 m of the truth, but fine crops come from the full map, so a wide footprint around a spot > 1,000 m away still contains
  the true area and the fine stage finds it. Those are leaks, not impostors. Counted correctly (`imp_count.py`: false accept = accepted and
  > 1,000 m off): **297 false accepts / 1,172 leaks**; tuav 157 of 1,425 (11 %), mt_old 2023 77, ImperialCA 20, P4 15, ControlledRelease 16.
  Leak frames test nothing; the comparison with imp_fit is paired per frame on the false-accept count, mostly carried by tuav, where the
  footprint is small and no leak occurs (10 leaks).

- **E4 canvas-fit confirmation (real run, 4,010 frames, s4_fit_confirm vs sv_s250bf_x130):** tuav +0.028 +- 0.016, P4 +0.008 +- 0.009,
  HyTES +0.006 +- 0.006 -> primary +0.014 (replay said +0.013); wrong answers 28 -> 16 (replay said the same). **Canvas fit confirmed.**
  (Impostor run imp_fit queued.)
- **Fill mask (s3_fitmask vs exh3_fit, same 1,600 subset frames, both canvas fit):** tuav +0.010 [-0.004, +0.027], P4 **-0.0095**
  [-0.022, +0.002], HyTES +0.006 [-0.004, +0.015]; primary +0.002; wrong 13 -> 10. Mechanism check: with the mask, matches on fill are only
  4-6 % of all matches, so the fill was not a large source of matches once the canvas holds the whole query. **Rejected** (P4 below -0.005,
  primary gain within noise).

- **E4 impostor run of canvas fit (imp_fit vs imp_base, MASK 1000, paired on 3,921 frames):** real false accepts (> 1,000 m off) 293 -> 313
  (+20, sign test z +1.98; tuav 153 -> 165): **fails "false accepts not up" at the current bars.** Scale check: fit's false accepts sit
  closer to the bar (inliers / bar median 1.15 vs 1.20 base): the larger canvas adds matches to impostors too, just above the bar. Raising
  the canvas-fit bars x1.05 leaves <= 252 (upper bound: a removed accept may be replaced by another candidate's; same approximation for both);
  base at its bars 297. Cost by replay (all 4,010 frames, load-normalised): fit at bars x1.05 = **+0.0124 +- 0.0070**, wrong -13 (x1.00:
  +0.0133, -12; x1.10: +0.0129, -15). **Decision: canvas fit with bars x1.05 (accept 145, fallback / centre 188, early exit 322).** The
  false-accept count at x1.05 is computed, not measured: it is confirmed in the final bundle's impostor run (all adopted changes at once, one
  run instead of one per change).
- Impostor run integrity: 89 tuav frames missing (2 of 10 workers died at the same second, 02:24:46, during the cluster incident). Cause = an
  engine bug, see next item; the comparison above is paired on the frames both runs have.
- **Engine bug found (verify step):** `ir_engine._pass` cancels every pending crop read (line 955) BEFORE verify_accept reads crops back from
  `futures` (line 972): a crop still being read (slow filesystem) raises CancelledError and kills the worker. Second defect in the same code:
  the gsd retry replaces `futures` and `q05`, so a regsd candidate is verified with ITS homography against the PRIMARY-gsd crop and query; the
  exhaustive logger computes verify z the same way, so replay copies the defect (which is why replay still matched real runs 4,010 / 4,010).
  Fix (pending, needs logger + engine together and a parity check): keep the raw crop and query of each candidate with it. Impact first: count
  verify answers whose candidate was a regsd one.

## Stage 5, first controlled arm: train at the canvas-fit size (rule fixed before any result)
- Why: canvas fit is adopted, but every checkpoint was trained on 640 x 480 canvases with the query cropped. Canvas sizes canvas fit gives on dev
  (`canvas_dist.py`, from the logged query shapes): width always 640; height tuav median 672 (p10-p90 area x1.33-1.47), HyTES 608 (x1.00-1.33),
  P4 576-640 (x1.00-1.69); 2 % / 17 % / 20 % stay at 640 x 480. One fixed training canvas of 640 x 704 covers ~98 % (batches still stack).
- Change: `HIF_CANVAS` in hiflib.py and thermal_uav lowlib.py (default 640x480, unchanged for everything else); CPU smoke: HyTES and tuav pairs
  render at 704 x 640, the query reaches row 657 (was cut at 480).
- Arm: the N6 / N8 / N14 recipe exactly (stock init, v2 labels, 40 % Thermal-UAV, layer2+3 at 0.1 x lr, 250 steps, seeds 0 / 1 / 2, 3-seed soup)
  with only the canvas changed (`ft5c.sbatch`). Control = the existing soup N6814_s250 (640 x 480). Both scored with canvas-fit inference,
  exhaustive logs on the 1,600-frame screening subset (rho 0.88 with full dev), same bars (s250 x 1.128 x 1.30).
- Rule: replay both at bars chosen on dev-A, scored on dev-B and swapped. The 640 x 704 canvas becomes the training canvas of every later
  Stage 5 arm if its primary is >= +0.005 over the control and no group is below -0.005; otherwise 640 x 480 stays (cheaper). Both soups are also
  read against s250 + canvas fit (exh3_fit, same frames): whether this recipe adds anything over s250 once canvas fit is on.
- **First attempt invalid (caught at 10 min, cancelled):** at 640 x 704 and batch 12 one step ran out of GPU memory at step 110, and then EVERY
  later step did (141 of 250 skipped): the skip handler cleaned up inside the `except` block, where the traceback still pinned the step's
  activations. Seed 0 trained on 109 batches, not 250. Fixes in train_hif.py: cleanup after the except block; `--accum` (2 micro-batches of 6
  = the same 12 pairs per step at ~half the peak memory); a run stops if more than 1 % of its steps are skipped. Known difference from the
  control: LoFTR's loss is a mean over the batch's matched cells, so two micro-batches weighted by pair count give nearly, not exactly, the
  same gradient. Audit: none of the 39 earlier training logs has a skipped step (the control N6 / N8 / N14 included), so earlier results stand.
  Invalid runs kept as `N6c_c704_seed{0,1}_INVALID_oom`.

- **Result (both screens complete, 1,600 / 1,600 frames, no worker errors; 10 workers each, same subset, same bars rule):**
  640 x 704 soup - 640 x 480 soup: primary **+0.0007 +- 0.0095** (bars tuned on the other fold: -0.0018); HyTES -0.004, P4 +0.0085,
  tuav city1 **-0.0075**, village5 / city7 0.000; wrong -2. **Rule not met (needs >= +0.005, no group < -0.005): training stays at
  640 x 480.** Mechanism (likely): the matcher is convolutional with a grid-relative position encoding, so 640 x 480 weights already carry
  to larger canvases (canvas fit's +0.014 needed no retraining). Caveat: the 704 arm used 2 micro-batches (nearly, not exactly, the same
  gradient); the CI (+-0.0095) cannot exclude a ~+0.005 effect, but the rule keeps the cheaper choice.
- **Both soups vs s250, all with canvas fit (same 1,600 frames):** 640 x 480 soup +0.013 +- 0.010 (tuav village5 / city7 **+0.046**, city1
  +0.0005, HyTES +0.016, P4 **-0.008**); 640 x 704 soup +0.0135 +- 0.011 (v5 / c7 +0.046, city1 -0.007, HyTES +0.012, P4 +0.0005).
  **The soups' real-thermal gain is on village5 / city7, the areas their 40 % Thermal-UAV training data comes from, and absent on city1.**
  So for any arm trained with Thermal-UAV data, v5 / c7 is in-sample: **training decisions judge real thermal on tuav city1 + P4 only**
  (v5 / c7 still reported). Under that reading neither soup beats s250 + canvas fit on real thermal (city1 flat or negative, P4 mixed);
  their HyTES gain (+0.012 to +0.016) is the only clean one.

## Stage 5, data arm: synthetic thermal-like pairs (rule fixed before any result)
- Why: no P4 training data exists and Thermal-UAV's unseen area is city1, so only generalisation can move city1 / P4 (soups: city1 ~0).
- Renderer `hiflib.make_syn` (HIF_SYN_P = share of positives replaced; default 0 with no extra random draw, so old recipes are unchanged):
  a map patch at the row's run-time gsd (height +-10 %), drawn as a rectified frame (rotated footprint north-up, 0 fill, footprint size from
  the row's camera), thermal look (polarity p 0.5, gamma, low resolution x1-2.5, blur, noise, column stripes, CLAHE), +-3 deg / +-5 % warp
  for metadata error; window = the same map, degrade_map jitter. **H checked on CPU: canvas warped by H vs window (no look) NCC median 0.993
  (min 0.959, 24 pairs, 0 failures); H shifted 40 px: 0.194.** gsd 1-8 m/px, query valid share median 0.61 (HyTES-like).
- Arm: exactly the control recipe (N6: stock init, v2 labels, 40 % Thermal-UAV, layer2+3, 250 steps, seeds 0-2, 640 x 480, no micro-batches)
  + HIF_SYN_P 0.3; 3-seed soup N6c_syn30; screen on the 1,600 subset (14 workers), canvas-fit inference, bars x1.128 x1.30.
- Rule: vs the control soup N6814 on the same frames, bars by fold replay; real thermal judged on **tuav city1 + P4** (v5 / c7 in-sample).
  Adopt synthetic data for the long runs if city1 + P4 mean >= +0.005 and HyTES not below -0.005. Known limit: synthetic pairs carry map
  texture, not real heat signatures (hot roofs, cold water at night); only real frames can tell if that matters.

- **Result (s5_scr_syn30 vs s5_scr_N6814, same 1,600 frames, no errors; training: 3 seeds, 0 skipped steps, HIF_SYN_P=0.3 verified in the
  live process environment): NOT ADOPTED.** Primary +0.0031 +- 0.007 (tuned +0.0011); HyTES +0.007, **P4 +0.011** (at every bar scale),
  **city1 -0.008**, v5 / c7 -0.009; wrong -1. city1 + P4 mean +0.0015 < +0.005. Lead, not a result: P4 (about 1,000 m, f = 155 px, blurry)
  resembles the low-resolution synthetic rendering, city1 (low, sharp) does not; 200 P4 frames cannot separate +0.011 from noise.

## W1: the whole crop in one LoFTR call (PLAN_V3 4b)
- Code (default off): `match_minima.WHOLE_MAP` (cfg `map_side: "whole"`): the grid policy yields one view, the query canvas at fit size and the
  whole crop (padded to x32) as image 1; centre stage unchanged. Arm hif_s250_bf_x130_fit_whole_exh.
- Smoke (30 frames: tuav 12, P4 6, HyTES 12) before the subset run: every grid run must log 1 window; time per frame and inliers vs exh3_fit
  on the same frames; GPU memory per worker.
- Rule (subset run vs exh3_fit, same 1,600 frames, bars by fold replay): section-2 rule of PLAN_V3 plus the Orin time gate (E3 method).

- **W1 result (s4_w1 vs exh3_fit, same 1,600 frames, no worker errors): REJECTED.** Primary **-0.0086 +- 0.012** (bars tuned on the other
  fold -0.015); HyTES **-0.021**, P4 **-0.010**, city1 0.000, v5 / c7 +0.0075; wrong -2. Mechanism (measured): the whole crop lowers
  look-alike inliers as intended (tuav best wrong window median 87 vs 104, wrong -2) but fewer frames get any correct window (tuav 587 vs
  595, HyTES 608 vs 618): in a much larger map image a weak true match more often loses mutual-nearest-neighbour status to a distractor.
  Not faster either (tuav 104 vs 98 s per exhaustive pass). The map side stays a grid of query-sized windows.
  **Mechanism re-checked frame by frame (w1_why.py, 16 Nov afternoon; corrects the one-line reason above):** frames W1 scores lower:
  HyTES 43 (position 36, rejected 4, wrong 3), P4 11 (all position), tuav 17 (rejected 10, lost correct window 2, position 3, wrong 2);
  frames W1 scores higher: HyTES 24, P4 7, tuav 7 (**6 tuav wrong answers fixed**). So W1 does what it was meant to on look-alikes, but
  loses more through (1) position precision on HyTES / P4 (36 + 11 frames worse vs 23 + 7 better; one H over the whole crop, likely with
  more near-tolerance outliers), and (2) weak scenes: the 10 tuav rejected frames are one dusk flight (~19:13), where e.g. frame 0073 drops
  from 345 to 49 inliers at the retry gsd and 178 to 31 at the primary gsd; on most frames correct-window inliers barely change (tuav
  median 982 vs 990), so this is not a coordinate bug but mutual-nearest-neighbour dilution (a true match must win against ~15,000
  map cells instead of ~5,000), which only weak, low-contrast scenes lose.
- **Verify-fix regression caught by `replay --validate` (and fixed):** with the first verify fix, 7-10 verify answers on gsd-retry candidates
  scored -20 in the real run but +10 in replay (W1 and CLAHE runs; replay note `verify_regsd_quirk`). Mechanism: placement
  (`result_oblique` -> `position_ray`) uses the engine's current rectifier `self._rq`, which at verify time is the PRIMARY-gsd one; the old
  code also used the primary-gsd crop shape, and the two errors cancelled; fixing only the shape broke placement. Proper fix: each verify
  candidate carries its own rectifier and gsd (`rq`, `g`), so H, rectifier, tile and crop shape are all from one gsd (what the logger and
  replay compute). **Decisions are unaffected**: W1, CLAHE and the screens were judged by replay on logged (correct) positions; only real-run
  points of those few answers were wrong. **Smoke (vfix_smoke, the 13 mismatched frames, W1 arm): real answers = replay on 13 / 13 (100 %),
  8 of them verify-on-retry placements**; KirunaSE 0.77 (0.33 with the first fix). The engine now places verify answers consistently, cannot
  crash on a cancelled crop read, and the logger's verify z uses the retry query and crops.

## Audit 4c: the query's 8-bit conversion (rule fixed before any result)
- Never tested as the PRIMARY input (CLAHE / local contrast normalisation existed only as optional second looks). Pair-level scores do not predict
  real-thermal pipeline results (rho -0.21, Stage 1), so the test is a pipeline run on the 1,600-frame subset.
- Code (default off): cfg `primary_look` (ir_engine `look` starts with it; the exhaustive logger applies it in `windows()`), e.g. "qry:cl2".
  Transforms keep the rotation fill at 0. Arms hif_s250_bf_x130_fit_{cl2,lcn8}_exh (CLAHE clip 2, LCN sigma 8 px), query side only.
- Rule: each vs exh3_fit on the same frames with bars by fold replay (a contrast change moves inlier counts, so bars must be re-tuned: scale
  check of correct vs wrong inliers first); adopt by PLAN_V3 section 2. Expected mechanism if it helps: more matches on flat / low-contrast
  real-thermal scenes (tuav night, P4) -> look there first.
- **CLAHE result (s4_look_cl2 vs exh3_fit, same 1,600 frames, no worker errors):** primary **+0.0070 +- 0.0076** at the logged bars,
  +0.0045 +- 0.0077 with bars tuned on the other fold (f 1.00 / 1.15); HyTES +0.011, P4 +0.002, city1 -0.002, v5 / c7 +0.0125; wrong -2.
  Scale check: correct-window inliers tuav 970 / 990, P4 2169 / 2212, HyTES 622 / 632; wrong-window 101 / 104, 84 / 85, 71 / 73: the same
  scale, so the bars carry over. Mechanism (hypothesis): local equalisation helps the low-contrast HyTES thermal; real thermal unchanged.
  **Not adopted on this evidence (CI includes 0).** The subset is a screen: the better of CLAHE / LCN goes to one full-dev run (4,010
  frames) if it stays positive, and is adopted only by the section-2 rule there. (Run used the verify-fixed engine; the reference did not:
  at most the few regsd-verify frames differ.)
- **LCN result (s4_look_lcn8, same 1,600 frames, no errors): REJECTED.** Primary +0.0039 +- 0.009 (tuned +0.0011); HyTES +0.005, P4
  **-0.006**, city1 -0.0035, v5 / c7 +0.020; wrong -4. Scale check: correct-window inliers tuav 996 / 990, P4 2105 / 2212, HyTES 608 / 632;
  correct windows on the same number of frames: LCN changes nothing systematic.
- **CLAHE goes to full dev** (positive at both bar choices, the better of the two): the 2,410 dev frames outside the subset are logged in two
  shuffled halves (s4_cl2_rest0 / 1; 1,208 + 1,202 frames, same arm and logger), and the union with s4_look_cl2 gives all 4,010 frames,
  paired with exh3_fit. Adopt only by the section-2 rule on the full set (primary CI > 0, no group < -0.005, wrong not up).
- **CLAHE on full dev (4,010 frames = s4_look_cl2 + s4_cl2_rest0 / 1, no worker errors; vs exh3_fit): REJECTED.** Primary **+0.0025 +- 0.0044**
  (bars tuned on the other fold +0.0019 +- 0.0043); HyTES +0.002, P4 +0.002, city1 +0.001, v5 / c7 +0.005; wrong +0. The subset's +0.007
  (HyTES +0.011) shrank on all frames: a screening estimate regresses, which is why the full-dev step exists. The query conversion stays the
  1st-99th percentile stretch.
- A1 footprint-overlap check closed without running: the Thermal-UAV labels at hand (ftlow, 505 rows, local map x / y) do not identify s250's
  own training flights; every decision is paired on the same frames and tuav city1 (unseen by s250) is reported apart, so the overlap would only
  change how absolute tuav numbers read.

## Dev-A / dev-B (1.5), fixed before any replay result
- A: ControlledRelease x2, MeteorCrater_tc, mt_old MeteorCrater, mt_old FerraraIT, ImperialCA, KirunaSE (fold 0 sites; 1,105 frames);
  tuav_val city1 + nudt + city7 (842); P4_val300 files 0-149.
- B: CanyonLands_tc, mt_old CanyonLands, YoloCA, AgulhasBox5ZA x2, mt_old Agulhas, SwartbergBox7ZA (fold 1 sites; 1,180 frames);
  tuav_val village5 (583); P4_val300 files 150-299.
In `replay.fold_of`. A rule is tuned on A and scored on B, then swapped.

## Full-dev validation (15 of 16 sets; tuav_val pending)
- Answers with logging on vs sv_s250bf_x130: 1,085 / 1,085 identical (job C); 1,490 / 1,500 (job B). Of the 10: 9 are unanswered frames
  whose post-fine guess differs (0 points both), 1 is a deadline-bound P4 frame (val_0244, answered in the logging run). A plain repeat of
  the reference run differs on 15 frames by the same test, so this is timing noise, not the logging.
- Replay of the run's own config: 2,585 / 2,585 frames, same points on every set.
- **Counterfactual** (the real test): replay at bars x1.00 (106 / 138 / 138 / 236) from logs made at x1.30, against the real x1.00 run
  sv_s250bf: **2,584 / 2,585 frames identical**, 0.7725 vs 0.7733. The 1 miss: a high-altitude Agulhas frame where the real run hit the
  deadline because crop reads took 13.9 of its 23 s; the logs had no crop times. Fixes: replay treats match-cache repeats (duplicate
  spots) as free, as the engine does; the logger now records crop read time per candidate (from the next logging run on). Until then
  replay timing is exact except for crop waits, which matter only on the slow-crop high-altitude sets (mt_old Agulhas median 22 s).

## Loss breakdown (1.3), 15 sets, 2,585 frames (tuav_val pending)
Class rule for "the right place was offered": the truth lies inside some candidate's crop (within 128 m + half the footprint of a spot;
crop rule tile_footprint). A fixed 200 m first used was too tight: correct placements occur up to 864 m from the nearest spot.
Points lost per frame (score scale), all 15 sets: score 0.7818; ceiling (a valid window within 2 sigma exists) 0.8588.
| class | lost | where |
|---|---|---|
| never matched (truth in a crop, no valid window within 2 sigma) | **0.118** | mt_old Agulhas 0.62 of its 0.70 loss, Agulhas 121336, MeteorCrater x2; height > 2000 m: 0.36 per frame, 500-1000 m: 0.13 |
| position (answered 1-8 sigma) | 0.045 | P4 0.14, KirunaSE 0.22, Swartberg 0.09 |
| rejected (correct window under its bar) | 0.028 | MeteorCrater x2, ControlledRelease 0428; best correct window = 0.54 of the bar (median), 0.73 (75th pct) |
| coarse miss (truth in no crop) | 0.019 | Agulhas 121336, mt_old Agulhas, MeteorCrater |
| wrong (> 8 sigma) | 0.009 | 8 answers: top5 3, verify 3, regsd 2 (ControlledRelease 0204, YoloCA, mt_old MeteorCrater) |
| decision (a correct window clears its bar but the chain did not take it) | **0.000** | |
Never-matched frames split further (305): the geometry gate never rejected a correct placement; 201 have no valid window anywhere near the
truth, 104 only a weak placement 2-8 sigma off.

**Reading.** On these sets the decision layer loses nothing (deadline, stage order, early-exit window choice: 0) and bars cost 0.028, mostly
on correct windows at about half the bar, which no bar change can take without impostors. The loss is the MATCHER not finding high-altitude
HyTES scenes (Agulhas, MeteorCrater: 0.12 of 0.22 lost), then position error on answered frames (0.045). So Stage 3 (mechanics / bars) has
little to win here; the effort belongs in matching at large footprints / coarse gsd (what LoFTR sees: gsd, crop, preprocessing, training
data at > 1500 m) and in the position step.

## Re-review of every rejected mechanics item (user request, 16 Nov afternoon)
Each re-read for: sample (full dev 4,010 or subset 1,600), scale check, mechanism, possible test flaw, uncertainty.
| item | evidence | sample | verdict | confidence |
|---|---|---|---|---|
| early exit off (all windows) | +0.0002 +- 0.0043 over canvas fit; 45 frames move across a band edge both ways, 3 wrong fixed; costs time | full dev, replay | neutral: early exit stops only at >= 307 inliers, already decisive | high |
| verify threshold 80 | changes 2 frames | full dev | neutral by construction | high |
| window agreement (sum over agreeing windows) | -0.002 to -0.010 after re-tuning the bar; impostor sums grow as much as true ones | 15 sets, re-tested after the audit | rejected | high |
| pooled RANSAC | first test mis-scaled; re-tested on its own scale (2.5-6 x bar): never better than no pooling | full dev | rejected: overlapping windows duplicate matches, outlier windows pollute the pool | high |
| median position of agreeing windows | worse than the single best window | full dev | rejected: weaker windows dilute the best placement | medium-high |
| re-centring every accepted candidate | no gain | full dev | rejected | medium |
| **fill mask** | primary +0.002; tuav +0.010 [-0.004, +0.027], HyTES +0.006, P4 -0.0095 [-0.022, +0.002] | **subset only** | **under-tested: the P4 interval reaches +0.002 and two groups were positive -> full-dev re-test queued** (s3_mask_rest0 / 1 + the subset logs) | low until re-tested |
| whole crop (W1) | -0.009 / -0.015 tuned; frame-by-frame classes above | subset | rejected; mechanism re-checked (position + dusk-scene match collapse vs 6 wrong fixed) | high |
| CLAHE | +0.0025 +- 0.0044 | full dev | neutral | high |
| LCN | +0.0039 +- 0.009, tuned +0.0011, P4 -0.006 | subset | rejected; the closer cousin CLAHE was neutral on full dev | medium |
| finer position refinement | error ~0.2 of a coarse cell, error / sigma flat over gsd | CPU, 3,549 answers | not cell-limited; total position loss is 0.042 / frame and refinement cannot reach the metadata / truth part | medium |

## Abstention layer from MVP_Orin `abstention-best` (user request, 16 Nov afternoon; d1 only, report-only)
- What it is (branch tip 7a5dae5, docs/FINAL_V1.md, preset configs/final_v1.json): `nadirx/final_rules.py` after the fine stage. Preset =
  **corroboration rescue only**: a frame left unanswered is answered at its best fine place (>= 12 inliers, geometry passed) when the six
  coarse rankers' soft vote around that place reaches T = 1.652 (fitted without d1 / HN120 / P4) with 2 ranker families agreeing and a
  look-alike limiter 0.7. Pose veto and answer-z veto exist but are off in the preset. The branch also turns attitude-from-the-match ON by
  default: that is a fine-stage change, not abstention, and is NOT included here (one change per test).
- Merge into repo_bench (backups *.bak_final): added nadirx/final_rules.py, abstain/corroborate.py, abstain/place.py; abstain_rec.py from the
  branch (adds only the accepted answer's verify z); pipeline.py: the abstain_hook (per-candidate positions) is on when final_rules is on,
  and the final_rules block runs right after fine inside try / except (a rule failure leaves the decision unchanged), as on the branch.
  Default off = the pipeline unchanged. Our coarse.py differs from the branch only by an optional descriptor skip (off) and logging, so the six
  ranker lists, and the scale T was fitted on, are the same. Branch unit tests on our install: check_final_rules ok, check_corroborate ok.
- Test: d1 (hif_d1truth + d1raw, 500 frames each), current best without (d1_best_fit105) and with (d1_best_fit105_abst, arm
  hif_s250_bf_fit_x105_abst) on the same GPU / workers. Checks: (1) identity: frames where no rule fired must have the same answer in both
  runs (the hook must not change results); (2) every rescue listed with its error; (3) score, answered, wrong.
- **Result on d1raw (user: d1raw is the accurate truth per the problem statement; report-only, 500 frames, 8 workers per GPU after a 12-worker run
  lost frames to GPU memory under canvas fit):** old default s250 bf x1.30 0.9244 (481 answered, 0 wrong); current best (canvas fit, bars x1.05)
  **0.9264** (480, 0); current best + abstention **0.9284** (481, 0). Identity check: 499 / 499 frames with no rule fired give the same answer
  with and without the layer (the hook only logs). The layer fired once: a correct rescue (4.5 m, +10, corroboration score 1.909 vs T 1.652).
  Each step is ONE frame of 500 (0.002): consistent with dev, not evidence alone. Adoption needs a dev run with and without (the rescue adds
  answers) and a truth-masked impostor run (rescues of off-target frames must not become false accepts).

## Stage 6 backbone test (user request, 16 Nov): can another network replace the ResNet?
- Pair level, the stage-0 dev pairs (3,000), same RANSAC and fold-fitted bars as Stage 2 (hif_cmp.py, ft_code/backbone_test.sh): s250 brute
  force; the ResNet backbone alone (s250 / stock); FROZEN DINOv2 B/14 and L/14 (last block and block 9; native 14 px patches and x1.75 input so
  a patch covers LoFTR's 8 px cell); ALIKED + LightGlue (stock keypoint / edge detector); MINIMA-EfficientLoFTR (speed candidate for the
  Orin; stubs for its unused joblib / pytorch_lightning imports).
- The coarse stage's DINO tokens cannot be reused here: ~7 m per token at the finest level, 128-dim int8, from a 320 x 256 query; fine
  matching needs features at 0.3-8 m / px with 8 px cells.
- Smoke (20 pairs each): s250 bf 492 / 22 median inliers true / impostor, 1.00 within 2 sigma; ResNet alone 209 / 12, 1.00; EfficientLoFTR
  168 / 0 (thr 0.2), 0.90; ALIKED + LG 12 / 4, 0.40; **frozen DINOv2 12-35 / 10-30, 0.10-0.30.** The DINO code was checked before reading
  that as a result: a map window against itself shifted (+28, +14) px gives 822-1,107 inliers and H translation (27.6-28.4, 13.8-14.0). So
  frozen DINOv2 really does not match thermal to map at this scale (RoMa's DINOv2 coarse stage works because it is trained on top).
  Full run queued (pair1 GPU 1 after the L1 screen).
- **How DINO works in the coarse stage (and why plain frozen DINO failed here):** the coarse token ranker uses DINOv2-B **block-9 VALUE**
  vectors with the production **thermal<->map LoRA** (token-search-final, `maplora`) and its PCA 768 -> 128; tokens are **centred** by the map's
  average token; the whole photo token grid is **correlated** with the map token sheet by FFT over the 5 km circle (template matching of the
  layout, not per-point matching), the 200 best spots re-ranked robustly, over 86 photo versions (7 headings x 5 scales x **both polarities**,
  then a refinement). In the ensemble it is one of five rankers in weighted reciprocal-rank fusion (tokens 2, BoQ/MegaLoc descriptors 2, CFOG fine
  1, CFOG coarse 1, structural 1; K 60, depth 10). Fine-scale variant with that recipe (`dinotok`: value facet, LoRA, centring, both
  polarities, MNN + RANSAC), smoke 20 pairs: LoRA 36 / 12 inliers true / impostor, **0.90 within 2 sigma**; stock DINO with the recipe 30 / 11,
  0.80 (plain output tokens 13 / 10, 0.30). So the recipe, not DINO itself, made the difference; but the separation is weak (3x vs 22x for
  s250 brute force): a candidate second opinion (accept / veto / verify), not a replacement. In the full backbone test.

### Stage 5 A: L1 10k screen (stock init, cosine + EMA, 10k steps), 16 Nov 17:50
1,600 screening frames, replay vs s250 bf + canvas fit (exh3_fit). Primary at f = 1: -0.016 +- 0.016; bars re-tuned on the other fold
(f 1.10 both ways): -0.008 +- 0.015. Per group at f 1.10: HyTES -0.014, P4 +0.007, tuav city1 -0.001, tuav v5c7 -0.025 (in-sample for s250,
expected), wrong +17. Real-thermal rule (city1 + P4): +0.007 and -0.001, both inside noise; HyTES loses.
Decision: L1 does not beat s250 -> not adopted. The longer schedule from the stock start roughly reaches s250 on real thermal but not on
HyTES. L2 (same schedule, s250 init) is the arm that tests whether more steps help; its screen follows training (~19:00).

### Why more training / more data does not raise the score (16 Nov 18:20; ft_code/why_train.py, why_loss.py; stage5/why_train.txt)
Same 1,600 screening frames, s250 bf + canvas fit (REF) vs four trained arms. Per group: share of frames with ANY correct window (valid, within
2 sigma: what the matcher can find at all), median best inliers at the correct place and at far (> 1 km) places, AUC best-correct > best-far.
| group | frames with a correct window: REF / L1 / N6814 / syn30 / N6c704 | AUC REF -> L1 | far inliers median REF -> L1 | far >= bar REF -> L1 |
|---|---|---|---|---|
| HyTES | 0.772 / 0.777 / 0.782 / 0.780 / 0.774 | 0.980 -> 0.979 | 70 -> 133 | 0.06 -> 0.36 |
| P4 | 1.000 / 0.995 / 0.995 / 0.995 / 0.995 | 0.990 -> 0.995 | 84 -> 142 | 0.10 -> 0.41 |
| tuav city1 | 0.995 for all | 1.000 -> 0.995 | 92 -> 161 | 0.08 -> 0.57 |
| tuav v5c7 | 0.990 for all | 0.992 -> 0.975 | 91 -> 176 | 0.16 -> 0.68 |
Where the current best loses (all dev frames, loss per frame): HyTES never matched 0.132, rejected 0.031, position 0.032, coarse miss 0.021;
P4 position 0.131 (31 % of its answers are 1-8 sigma off; median 0.75 sigma); tuav city1 position 0.037 (almost all of its loss); tuav v5c7 wrong 0.038.
Findings:
1. No arm finds more places: the share of frames with a correct window is unchanged (HyTES 0.772 -> 0.774-0.782; tuav / P4 already 0.99-1.0).
   The biggest loss (HyTES never matched, 0.13) needs high-altitude frames that the training data does not contain: the 35,359 line-labelled hard
   frames (mostly high altitude) were excluded from training (PLAN_V3 0.3), and step B showed no matcher places them.
2. Where the place IS found, s250 already separates right from wrong almost perfectly (AUC 0.98-1.00): little left for training to gain there.
3. What remains on real thermal is POSITION (city1 0.037, P4 0.131): brute force answers come from coarse cells (8 px of the canvas) with no
   fine refinement, and coarse training does not target sub-cell precision. Arms only reshuffle frames across the 1-sigma line
   (position->ok and ok->position in both directions).
4. L1 specifically inflated ALL matches: far-place inliers about doubled (70-91 -> 133-176) and the share of frames where a look-alike clears
   the bar went from 6-16 % to 36-68 %; AUC fell on v5c7. Brute force takes every mutual nearest neighbour (no confidence cut), so a model whose
   features match more readily everywhere gains inliers at wrong places too. The in-training check could not see this: it runs the matcher in
   loftr mode (confidence 0.2 cut) on ftlow val frames (village5 / city7, the same flights as training) and reports inliers of true pairs only
   (88.7 % -> 97.7 % correct, median inliers 90 -> 173: real, but in-distribution, and not the deployment mode).
Consequences for the plan: stop "more steps on the same data" arms; next levers are (a) position refinement of the accepted answer (fine stage or
sub-cell refinement on the accepted window only; mechanics, testable by a logged run), (b) high-altitude training data (re-register the excluded
hard frames, CFOG + RoMa agreement) for never-matched, (c) a training-time check in brute-force mode with far-place inliers, so checkpoints are
chosen on what the pipeline uses.

### Correction and position follow-up (16 Nov ~18:45)
- **L1 re-scored with a wide bar range** (the screen's default range x0.9-1.1 was too narrow for a model whose inliers moved x1.6-1.9 on both
  correct and far places: a scale check failure of the screen, not of the model). L1 at f 1.5: +0.009 +- 0.012 (HyTES +0.016, P4 +0.004, city1
  -0.014, v5c7 +0.018, wrong -2); fold-tuned (f 1.5 / 2.0): -0.001 +- 0.011. **L1 ties s250; it does not lose.** N6814 under the same range:
  best f 1.0, +0.013 +- 0.010 (v5c7 +0.046 is in-sample). Rule from now on: every screen uses SC=0.8..2.0. Finding 4 above (look-alike
  inflation) is mostly a scale shift that the bar absorbs.
- **Position refinement is not the lever** (why_pos.py, why_tilt.py, why_pnp.py on exh3_fit, all dev):
  - P4: windows agree to 3.8 m, error 15.6 m and grows with altitude (corr 0.69). The generator adds a per-flight boresight error of 0.5-2 deg
    (P4_SUMMARY.md); the final error correlates 0.84 with alt x tan(boresight). Tilt from metadata is already corrected (residual vs pitch /
    roll R^2 0.003). P4's position loss (0.131) is the simulated camera-mount error, not matching precision.
  - Planar PnP (logged on every answer) is worse everywhere: heights right (ratio 0.97-1.00) but attitude off ~3 deg on P4 and ~8 deg on
    tuav (near-nadir, narrow lens: tilt and translation trade off); median error P4 42 m vs 16 m, city1 50 m vs 3.5 m.
  - tuav city1: error 3.6 m vs window agreement 2.6 m; round 11 sub-cell positions (NADIR_SUBCELL) already gave no pipeline / d1-GPS gain.
  - The lever for P4 (and any real camera with a mount error) is a constrained attitude / boresight estimate from the match, not finer
    matching. Not run.
- L1 EMA 5k screen (bar range 0.8-2.0): at f 1: -0.000 +- 0.012 (HyTES -0.002, P4 -0.004, city1 +0.005, v5c7 +0.004, wrong +9); fold-tuned
  (f 1.30 / 1.75): +0.002 +- 0.010. Ties s250, like L1 10k. Steps 5k vs 10k: no difference.

### Current best confirmed by a real dev run (dev_best105, 16 Nov 18:08-18:58, all 4,010 dev frames)
| run | primary | tuav | P4 | HyTES | city1 | v5c7 | wrong |
|---|---|---|---|---|---|---|---|
| exh3_fit (canvas fit, bars x1.30, as logged) | 0.8545 | 0.9291 | 0.8557 | 0.7788 | 0.9583 | 0.9144 | 16 |
| dev_best105 (canvas fit, bars x1.30 x1.05) | **0.8553** | 0.9279 | 0.8557 | 0.7824 | 0.9562 | 0.9138 | 15 |
The x1.05 bars cost nothing on dev in the real run (+0.001, one wrong answer fewer). 20 log tracebacks = 10 cancelled zarr crop reads at
shutdown (asyncio "event loop is closed"), no frame lost. Impostor run (imp_best105) running; the x1.05 false accepts are confirmed only when it ends.

### 16 Nov evening: confirmations and the trained backbone test
- **Current best impostor run (imp_best105 + imp_best105_c, MASK 1000, all 4,010 frames): 271 false accepts / 1,145 leaks**, vs imp_base 297
  (paired: -26, sign test z -2.48) and vs canvas fit at the old x1.30 bars (imp_fit) -46 (z -6.51). With the dev run (0.8553, wrong 15) the
  current best (s250 bf + canvas fit, bars x1.05) is confirmed on both counts.
- **Abstention layer on dev (dev_best105_abst vs dev_best105, 4,010 frames):** primary 0.8553 -> **0.8557**, HyTES +0.0006, tuav +0.0005, P4 =,
  wrong 15 -> 15, answered +5. 7 rescues, all correct (MeteorCrater 2015 x4 at 30-53 m, tuav x3 at 3-8 m); 12 frames changed: 8 up, 4 down (the
  down ones are frames where no rule fired: run-to-run timing). Small positive; adoption waits for its impostor run (false accepts must not rise).
- **Trained backbone test (user: replace the ResNet with DINO; verify first).** Same recipe in both arms: frozen source -> new adapter (GroupNorm,
  1x1 to 256, 3x3 residual) -> LoFTR coarse transformer init s250, trained 2,500 steps (lr 5e-5, adapter x20, cosine, batch 12), fine branch =
  frozen ResNet. Scored by brute force on the dev pair set (points per true pair; s250 bf 8.14):
  | step | ResNet arm | DINOv2-B + thermal LoRA arm (14 px per LoFTR cell) |
  |---|---|---|
  | 500 | 8.91 (rerun 8.90) | 7.06 |
  | 1,000 | (scoring) | 7.22 |
  | 1,500 | (scoring) | 7.43 |
  **DINO: closed** by the rule fixed before the run (must beat the ResNet arm AND reach 8.5): -1.5 vs the identical ResNet arm, -0.7 vs s250,
  +0.2 per 500 steps. Mechanism: the frozen DINO tokens carry less cross-modal geometric information than the frozen ResNet map (raw-feature
  test: 3.5 vs 7.26), and a trained adapter + transformer does not recover it.
  **New lead: the ResNet arm itself** (adapter + transformer retrained at 5x lr) gives +0.77 at pair level, reproduced (8.91 / 8.90), near-shift
  accepts 0.010 -> 0.036-0.042. Pair level has mispredicted the pipeline before, so this needs a pipeline screen (engine must load the adapter).
- **W3 finer half (w3_g075_c, 615 screening HyTES frames >= 1,000 m, grid windows at x1.0 and x0.75): CLOSED** by the rule fixed before the run
  (>= 3 % of frames found only at x0.75). x0.75 finds a correct window that x1.0 misses on 0.6 % (1,000-2,000 m) and 1.0 % (>= 2,000 m); median
  best inliers fall (1,078 -> 920, 807 -> 749). With the coarser half (x1.5: 0.0 %), matching gsd is not the lever for high altitude: above
  2,000 m 42-45 % of frames have no correct window at any scale. High altitude is a content / data problem.
- Engine loads the trained adapter model (match_minima.load_matcher patch: SWAP_LOADED resnet, 0 missing / 0 unexpected, 23 workers);
  pipeline screen s6_scr_swapres500 running (1,600 frames).
- Thermal-UAV model-free CFOG labels (tuav_cfog_label.py validate, 445 of the 505 fused-label frames; job 809027, 18:11-18:17): error vs the
  fused labels median 2.23 m, p90 4.4 m, 85 % within 4 m, 1 % > 8 m; gate z >= 3.97 keeps 51 % at 91 % within 4 m. Usable labels, but the
  diagnosis puts Thermal-UAV at 0.99 frames with a correct window and AUC ~1.0, so labelling all 6,646 frames is low priority.
- **Fill mask on full dev (s3_fitmask + s3_mask_rest0 / 1 / 1c = 4,009 frames vs exh3_fit): REJECTED.** Primary -0.0014 +- 0.0045 at the
  logged bars, -0.0072 +- 0.0054 with bars re-tuned on the other fold (f 0.90 / 1.50); HyTES +0.003, P4 -0.009, city1 0.000, v5c7 +0.003, wrong -1.
- **W1 as a second opinion (ft_code/w1_veto.py, replay of exh3_fit and s4_w1 on the same 1,600 frames):** keep the grid answer; drop it when
  the whole-crop run also answers and places it > D sigma away. D 8: +0.0061, wrong 13 -> 6, only v5c7 changes (+0.027; HyTES / P4 / city1
  0.000). Fold-tuned (D 6 / 12): **+0.0061 +- 0.0059**, but fold A -0.0012 (734 frames) vs fold B +0.0162 (866): the gain is village5 (fold B,
  in-sample for s250). Fails the both-folds rule on the subset; a veto only removes answers, so impostor false accepts cannot rise. Full-dev
  W1 logs (the other 2,410 frames) queued on pair4 to decide; engine cost if adopted = one whole-crop match of the accepted candidate.
- 16 Nov ~22:30, user: the contest does not allow earlier frames: multi-frame evidence closed.
- **Stage 5 D, WiSE-FT 50/50 (s250 + N6814 soup) screen, bars 0.8-2.0:** +0.0075 +- 0.0085 at f 1; fold-tuned (f 1.00 / 1.30) **+0.0071 +- 0.0091**;
  HyTES +0.014, P4 -0.0055, city1 -0.002, v5c7 +0.022 (in-sample), wrong -3. Passes the Stage 5 screen rule (HyTES >= +0.010, city1 + P4 mean
  -0.004 >= -0.005, wrong not up) -> finalist: full dev + impostor run under the section-2 rule.
- **Stage 5 B, L2 (s250 init, cosine + EMA, 10 k) screen:** -0.013 at f 1 (wrong +21), fold-tuned (f 1.30 / 1.75) +0.0024 +- 0.012: tie, closed.
- **Abstention ADOPTED.** Impostor run imp_best105_abst_c (4,010 frames, MASK 1000): **270 false accepts / 1,155 leaks** vs 271 without
  (paired -1, 5 discordant frames). With dev +0.0004 (7 rescues, all correct, wrong unchanged) it meets the rule: **current best = s250 bf +
  canvas fit + bars x1.05 + abstention (final_rules preset).**
- **Polarity, pair level (dev pairs, s250 bf):** inverted query alone 7.89 (-0.27); **both polarities, more RANSAC inliers kept: 8.38 (+0.24,
  CI +0.07..+0.48)**, up in every height band (500-1000 m +0.52, 2000-2500 +0.34, 2500-3000 +0.29); near-shift accepts 0.010 -> 0.018 (CI
  0..+0.025), random 0.009 -> 0.011; 143 vs 38 ms per pair. Passes the fixed rule on points (>= +0.15) with the impostor caveat -> pipeline
  screen s6_scr_inv (primary look qry:inv, 1,600 frames), replayed together with exh3_fit for the both-polarity answer.

## 17 Nov audit finding F1, CONFIRMED at runtime: canvas fit is NOT brute force on most Thermal-UAV windows
- `repo_bench/nadirx/fine_speed.py` `_direct()` takes the brute-force fast path only when the canvas long side == the wrapper's `img0_size`
  (640); any other canvas goes to MINIMA's wrapper, which resizes the long side to 640 and runs full LoFTR (coarse at loftr_thr 0 + fine stage).
- Runtime trace (env NADIR_PATH_TRACE=1, arm hif_s250_bf_fit_x105, 20 tuav frames, tag f1_trace): **564 of 667 matcher calls (85 %) took the
  wrapper** (canvas 672 x 640: 472, 704 x 640: 92); 103 were direct (640 x 640: 68, 576 x 640: 35).
- So "canvas fit +0.013 (tuav +0.028)" and every `*_fit*` comparison (bars x1.05, training screens, W1, swap, polarity inv, WiSE, abstention)
  measured a MIXED matcher: brute force on <= 640-px canvases, LoFTR + fine stage at ~0.9-0.95 scale on the rest. The comparisons are internally
  consistent (same path in both arms) but the mechanism of the canvas-fit gain is unknown, and bars x1.05 are calibrated on the mix.
- Next (plan 17 Nov, Now 3): flag NADIR_FIT_DIRECT=1 makes the fast path accept any canvas (multiple of 8, no padding) -> true brute force at
  the fit canvas; three-way ablation (bf 640 x 480 crop / true bf fit / as-run mix) on full dev.
- Tooling fixes (17 Nov audit): `stage1_loss.py` used only the FIRST tag per set (with exh3_fit_0,1,2 it scored 1,337 of 4,010 frames:
  0.8289 vs 0.8380 on all); now all tags, de-duplicated. Any earlier loss breakdown run on several shard tags covered one shard only.
  `e1_bundle.py` set frames outside folds A / B to 0 in the fold-tuned vector (no effect on dev, where every frame has a fold); now the baseline.
  ft_code synced from the cluster and put under git (with an engine snapshot); results registry REGISTRY.md (ft_code/registry.py).
- **ResNet-adapter screen (s6_scr_swapres500 vs exh3_fit, 1,600 frames, bars 0.8-2.0; run on the mixed fit path, F1):** f 1.0 +0.0161 +- 0.0124;
  **fold-tuned (f 1.15 / 1.50) +0.0179 +- 0.0123**; at f 1.15: HyTES +0.0165, P4 -0.0075, city1 +0.0005, v5c7 +0.0733, wrong -10. Passes the
  Stage 5 screen rule (HyTES >= +0.010, city1 + P4 -0.0035 >= -0.005, wrong down) -> finalist. CAVEAT: most of the primary gain is v5c7, whose
  frames are in the training data (in-sample); clean real thermal (city1 + P4) is flat / slightly negative. Real evidence = HyTES +0.016 and
  fewer wrong answers. Full-dev confirmation goes on the matcher path chosen by the three-way ablation (exh4_tbf).

## 17 Nov 01:20: training batch and the corrected baseline (rules fixed before any result)
Code (all smoke-tested, see logs/smoke_batch.out on the cluster):
- train_hif.py `--lora R` (LoRA on q/k/v/merge of the 8 coarse layers, base frozen, merged at save), `--freeze-coarse` (adapter-only),
  `--coarse-attn full` (exact softmax via torch SDPA; matches LoFTR FullAttention to 1.4e-6). Checks: step-0 checkpoint == s250 exactly for all
  three; LoRA 0.26 M trainable, merged checkpoint has the stock key set; frozen arm leaves the coarse weights unchanged (0.0) and trains 0.66 M.
- Engine `NADIR_COARSE_ATTN=full` (repo_bench match_minima.load_matcher) and the pair scorer (hif_cmp.py) apply the attention switch at load.
  BUG FOUND in the smoke: the pair scorer imports match_minima from full_v/repo_v4 (not repo_bench), so the switch is applied in hif_cmp.py itself
  (earlier pair scores unaffected: both loaders are identical for stock checkpoints; the swap kind wraps inside hif_cmp).
Arms (same recipe: s250 init, lr 5e-5, cosine warmup 200 over 2,500 steps, batch 12, seed 0, checkpoints every 500):
| arm | change | control (same recipe) |
|---|---|---|
| b_lora16 | LoRA r16, transformer frozen | lr5e5_noad (full fine-tune, no adapter; done, 2,500 steps) |
| b_attn | exact softmax attention, full fine-tune | lr5e5_noad |
| b_adfrz | conv adapter, transformer frozen | swap_resnet_b (adapter + full fine-tune; 500/1000/1500) |
| b_adfw1 | conv adapter + brute-force-aligned loss (--feat-w 1.0) | swap_resnet_b |
Rules:
1. Pair level (dev pairs, brute force; score_batch.sh), at equal steps (best of 500 / 1000 / 1500): an arm goes to a pipeline screen if it beats
   its control by >= +0.10 points per true pair, or is within -0.05 with lower random + near-shift impostor accepts.
2. Pipeline screen (1,600 frames, on the matcher path chosen below, bars 0.8-2.0 fold-tuned): the Stage 5 screen rule; then full dev + impostor.
3. Matcher path (three-way, exh4_tbf vs exh3_fit vs exh_s250bf): the higher fold-tuned primary wins; if the difference is inside the CI, true
   brute force wins (one matcher, the one we train for, simpler TensorRT). Consequence either way: bars re-derived, a dev + impostor baseline run
   on the chosen path, and the finalists (adapter, polarity, WiSE) re-screened on it.
Scheduling: b_lora16 on rpgpu028 GPU 0 and b_attn on rpgpu005 GPU 1 now (accumulation 6, low memory); b_adfrz -> b_adfw1 -> scoring in pair job
6 (submitted by a local gate when pair 4 ends: the account's submit limit forbids queueing it now); pair 7 after pair 5: exh4 continuations +
scoring. Analyses fire on union coverage (ops/auto_union.sh + ft_code/covered.py), so time-limit cuts and continuation tags are handled.

## 17 Nov 02:20 results
- **WiSE-FT 50/50 full dev (s5_scr_wise50 + rest0 + rest1 = 4,010 vs exh3_fit, mixed fit path): CLOSED.** f 1: +0.0016 +- 0.0051; fold-tuned
  +0.0012 +- 0.0052; HyTES +0.003, P4 -0.0037, city1 -0.0011, v5c7 +0.0089, wrong +3. The screen's +0.0071 regressed to noise (as CLAHE
  +0.007 -> +0.0025). Lesson: a 1,600-frame screen overestimates by ~+0.005; screens are filters only, full dev decides (adapter included).
- **Pair level, training batch (dev pairs, points per true pair; s250 bf 8.14):** control lr5e5_noad (s250 retrained at lr 5e-5, no adapter):
  8.55 / 8.06 / 8.55 / 8.18 / 8.24 at 500-2500; adapter run swap_resnet_b 8.90 / 8.71 / 8.88 at 500-1500 (random impostor accepts 0.009 vs
  0.012-0.028 for the control). So the adapter adds ~+0.35 over the plain higher-lr retrain at every step, and the higher lr alone adds up to
  +0.4 over s250 (but noisily). b_lora16 500: 8.56; b_attn 500: 8.63 (both at the control's level; later checkpoints pending).
- Observation -> new hypothesis H-soup: one run's checkpoints swing by +-0.5 points per pair (control 8.55 -> 8.06 -> 8.55); single checkpoints are
  a noisy pick. Test (no training): uniform soups of all checkpoints of lr5e5_noad and of swap_resnet_b, pair level (score_soups.sh, running).
- Seeds: second seeds of the adapter run (swap_resnet_s1) and the control (lr5e5_noad_s1) are queued alongside the pipeline continuations
  (ops/par_line.sh), so every finalist decision rests on two seeds.

## 17 Nov 10:55: overnight loss, fixes, and the queue now
- Nothing ran 02:37-10:14: pair 4 timed out 02:34 and pair 5 ended 02:37; both nodes drained "Kill task failed" one minute later (our MPS daemon /
  overlap steps could not be killed: rpgpu005 02:35:56, rpgpu028 02:38:14). Overlap steps (b_lora16 at ~1,675 steps, b_attn ~1,500, the k0/k2
  restarts) died with the jobs. Fix: ft_code/pair3.sbatch (no MPS, TERM 5 min before the limit + clean stop, no outside launches). User: cancel the
  account's other pending jobs (done: 6 jobs) and take any free GPU. Only the gpu partition has GPUs; our `iitp` reservation (rpgpu014-015) is
  held by multi-day jobs of another user.
- Queue (both pair3, 3 h, est. start ~11:47; each queue builds its own missing list, no cross-job waits):
  pair 6 GPU 0: true-bf part 1 -> polarity remainder + b_adfrz training; GPU 1: true-bf part 2 + b_adfw1 training -> pair-level scoring.
  pair 7 GPU 0: true-bf part 0 + swap_resnet_s1 (seed 1); GPU 1: lr5e5_noad_s1 (seed 1) -> pair-level scoring.
- Pre-run audit of the queued lines (17 Nov 11:20): all 8 scripts byte-identical local vs cluster (md5); every referenced arm JSON and frame
  list exists; the four continuation tags are absent (no stale keys: bench2 writes keys per set with `print >`, so a re-used tag would rerun stale
  frames); an empty missing list writes no keys and every worker skips (no accidental full run); `--seed 1` after `--seed 0` wins (argparse);
  the aligned-loss inputs exist (`is_neg`, `depth0` in ftcore/data.py:85,90; `conf_matrix_gt` from LoFTR supervision). Checkpoints: b_lora16
  COMPLETE (done marker, s500-s2500); b_attn s500-s2000 (s2000 full size, 46.3 MB). Gap fixed: scoring was only at the end of GPU 1's queue, so
  arms still training on GPU 0 would be missed; a final scoring step was added to both GPU-0 queues. Not verifiable before a GPU is free: the
  aligned-loss arm has never executed (static check only).
- **Correction (12:30):** CPU analysis job 809299 (no MPS, no overlap) hit its 1.5 h limit inside e1_bundle and drained rphm009 with "Kill task
  failed" (11:59:56). So the drains are not explained by MPS: the common factor is a job ending at its limit while a process is blocked in
  /scratch (Lustre) I/O, which cannot be killed. Six nodes are now drained this way (rpgpu005, 020, 028, 029, 030, rphm009); the login node's
  repeated timeouts point at the same filesystem. e1_bundle on 8 tags x 8 bar scales x 4 bundles is too slow for a short job.

## 17 Nov evening: root cause of the node drains, a hung /scratch storage target (OST0012)
- Pair job 6 (809297, rpgpu027, 14:18-17:14) did no work: its first step on both GPUs (`missing_union.py`) hung for the whole 3 h reading result files; 2 stuck processes at the time limit drained rpgpu027 ("Kill task failed", 17:14:56).
- Evidence: every hanging file (old checkpoints, `repo_bench/nadirx/fine.py`, stage6 cmp JSONs, exh4 parts) has its object on OST index 18; working files are on other OSTs. `lfs check osts` -> `scratch-OST0012: Input/output error (5)`, yet `lfs osts` lists it ACTIVE, so new files can land on it too (a push of `missing_keys.py` hung that way).
- Share of files with a stripe on OST18: sets 1,300 / 7,710; weights 333 / 1,914; repo_bench 64 / 361; MINIMA models 286 / 1,642; the torch install 2,106 / 12,758. Any job (pipeline, training, scoring, even `import torch`) can block on I/O, cannot be killed, and drains its node at the time limit. This, not MPS or our scripts, explains rpgpu005/020/027/028/029/030 and rphm009.
- Actions: pair7 (809298) held (`scontrol hold`); nothing new submitted. Readers now skip unreadable files (`ft_code/lustre_safe.py`: stat in a child killed after 3 s; used by missing_union, covered, registry, missing_keys2, replay.frames). pair3.sbatch stops at T-15 min and kills every python in its group. `missing_keys.py` and `prep_missing2.sh` on the cluster are themselves unreadable (renamed: `missing_keys2.py`). The local `engine_snapshot/nadirx/fine.py` (17 Nov 00:06) is the only readable copy of the engine's fine.py.
- Needs the cluster admins: OST0012 must be fixed (or deactivated, with the drained nodes rebooted). Until then no GPU work is queued.

## 17 Nov 23:00: pair-level training batch, scored locally from the readable cmp files (stage2_report, ref s250bf 8.14)
Readable: 29 of 40 cmp files (nad2000/2500, soupswres, s250pol, s250bb and 5 old ones are on the hung OST). Rule (fixed before): +0.10 pts/pair over the control lr5e5_noad at equal steps (best of 500/1000/1500), or within -0.05 with lower impostor accepts.
| arm | 500 | 1000 | 1500 | 2000 | best vs control best (8.55) | verdict |
|---|---|---|---|---|---|---|
| lr5e5_noad (control) | 8.55 | 8.06 | 8.55 | (8.18) | - | - |
| b_attn (exact softmax) | 8.63 | 8.48 | 8.65 | 8.64 | +0.10; near-shift accepts 0.020 vs 0.040 | pass (marginal), stable over steps |
| b_lora16 | 8.56 | 7.78 | 8.28 | 8.18 | +0.01 | fail (no gain, unstable) |
| swap_resnet_b (adapter) | 8.90 | 8.71 | 8.88 | - | +0.35 | pass (but near-shift accepts 0.026-0.036, higher) |
| soupnad (checkpoint soup of the control) | 8.41 | | | | -0.14 | fail |
vs s250bf (bootstrap): battn1500 +0.51 [+0.31, +0.75]; swresb500 +0.76 [+0.40, +1.15]; blora500 +0.41 [+0.17, +0.64]; nad500 +0.40 [+0.02, +0.72].
Pending (blocked by the storage fault): b_adfrz, b_adfw1, seeds (swap_resnet_s1, lr5e5_noad_s1), three-way matcher-path ablation, polarity screen completion.

## 21 Nov 14:48: storage fixed, queues restarted
- `lfs check osts`: no errors; all 354 result files that hung on 17 Nov read again (and the engine `fine.py`, checkpoints, cmp files). 7 GPU nodes idle.
- Old pair7 (809298, old job script) cancelled; pair6 / pair7 resubmitted with the current pair3.sbatch (TERM at T-15 min), 6 h: 809957 (rpgpu017), 809958 (rpgpu021). Same queue files as 17 Nov (md5 checked).
- Missing frames (union over original + restart tags): exh4_tbf_0 272 / 1,337; exh4_tbf_1 264 / 1,337; exh4_tbf_2 116 / 1,336; polarity screen s6_scr_inv 488 / 1,600. Prep took ~10 s (it hung for 3 h on 17 Nov). All 4 GPUs 44-99 % at +7 min.

## 21 Nov 15:30: the 11 pair-level results that were unreadable during the storage fault, scored (stage2_report, ref s250bf 8.14)
| arm | pts/pair | vs s250bf [95 % CI] | highest band (n 206) | near-shift accepted |
|---|---|---|---|---|
| soupswres (soup of adapter checkpoints) | **8.96** | +0.82 [+0.47, +1.17] | 7.56 (s250bf 6.35) | 0.032 |
| swresb1500 (adapter) | 8.88 | +0.73 [+0.38, +1.10] | 7.55 | 0.034 |
| battn1500 (softmax) | 8.65 | +0.51 [+0.31, +0.76] | 7.12 | 0.020 |
| s250pol (polarity, both looks) | 8.38 | +0.24 [+0.07, +0.47] | 6.87 | 0.018 (143 ms) |
| nad2000 / nad2500 (control) | 8.18 / 8.24 | +0.04 / +0.09 | 6.35 / 6.50 | 0.036 / 0.020 |
| s250bb | 7.26 | -0.87 | 4.54 | 0.006 |
| eloftr05 / aliked | 6.10 / 4.54 | -2.03 / -3.52 | 3.84 / 0.92 | |
Reading: the adapter soup is +0.06 over the best single adapter checkpoint (not +0.10: no separate adoption); it carries forward as the adapter's pipeline candidate. The adapter's gain is largest in the highest-altitude band (+1.2 pts/pair), the band where HyTES never-matched losses sit.

## 21 Nov 16:30: plan v4 started (user: max 2 nodes, all 4 GPUs, only required runs)
- **E0b, dev2 matcher path [REAL, laptop]:** lap_final13_g3 on 20 dev2 frames (101-2,008 m) with NADIR_PATH_TRACE: **359 of 359 calls on the true brute-force path, 0 through MINIMA's wrapper** (canvases 480-640 x 640). F1 does not touch the audit's dev2 numbers or the final camera; it is specific to the taller Thermal-UAV canvases. Production path = true bf; the three-way now only explains the 4,010-dev history.
- **Engine port (audit branch 21233ce):** adapter (swap_bb) and coarse-attention (arch_mods) vendored into the audit engine's match_minima; off = identical results on the 20 frames (status, error, points). Soup loads with 0 missing / 0 unexpected keys.
- **d1 check:** lap_best 0.8164 (429 / 500, 0 wrong). lap_final13_g3 failed twice reading the GLO-30 tile on the compute node: `nadir/thermal.py` sets GTIFF_MAX_CUMULATED_MEM_USAGE=8 GiB, and on the 8-CPU job libtiff ended with a 0.9 MB cap (not reproducible on the login node). Rerun queued inside pair7 (full node) with the variable set to 200 MB and a DEM pre-check.
- **Night [REAL, existing logs, dev_best105 on tuav_val]:** village5 day 0.904 (n 312) vs **night 0.982** (n 271), same area; city7 night 0.871; city1 day 0.956. No night penalty on real Thermal-UAV (s250-seen areas, ~300 m). tuav_test has 1,062 more night frames (901 in clean city1), report-only. -> Boson-nighttime (E5) not needed now.
- **E2 running:** dev2 laptop queue lap_final13_g3 + adapter soup (bars x1.0, x1.24 = pair-level bar ratio fixed before results) + softmax; cluster screens pair8 (soup) / pair9 (softmax) on the 1,600 subset, true bf, control exh4_tbf_*, start after pair6 / pair7 (2 nodes max). Rules in PLAN_V4 section 5 and the audit queue script.
- dev2 data (16 GB, without the unused descriptor banks) uploading to PARAM so dev2 arms and impostor runs can use the A100s.

## 21 Nov 17:00: three-way decided; training batch completed at pair level
**E0a three-way (replay, 2,119 frames all three runs cover; bars fold-tuned 0.8-2.0):**
| comparison | primary, fold-tuned | city1 / v5c7 / P4 / HyTES (f 1.0) | wrong |
|---|---|---|---|
| TRUE bf at fit canvas vs as-run mix (exh3_fit) | **-0.0066 +- 0.0054** (f 1.00 / 1.50) | -0.009 / -0.006 / -0.005 / +0.003 | +1 |
| TRUE bf at fit canvas vs bf at a 640 x 480 crop | **+0.0123 +- 0.0109** | +0.002 / +0.054 / +0.002 / +0.009 | -8 |
Rule (fixed 17 Nov): tie -> true bf. **Decision: production path = true brute force at the fit canvas** (`NADIR_FIT_DIRECT=1` where canvases exceed 640; dev2 / the final camera never exceed it). The canvas-fit gain is mostly the whole query; MINIMA's fine stage at a 640 resize adds at most ~0.007 on Thermal-UAV (not significant). CURRENT_BEST's 0.8553 was measured on the mixed path: the re-baseline (E1) supersedes it.

**Pair level (stage2_report, s250bf 8.14; rule +0.10 over the matched control at equal steps):**
| arm | 500 | 1000 | 1500 | 2000 | 2500 | verdict |
|---|---|---|---|---|---|---|
| control seed 1 (lr5e5_noad_s1) | 8.02 | 8.22 | 8.61 | 8.18 | 8.21 | control unstable on both seeds (best 8.55 / 8.61) |
| adapter seed 1 (swap_resnet_s1) | 8.65 | 8.85 | **9.02** | 8.76 | 8.77 | **adapter replicates** (+0.88 [+0.50, +1.27] vs s250; seed 0 best 8.90) |
| adapter only, transformer frozen (b_adfrz) | **8.99** | (training) | | | | +0.85 [+0.50, +1.26]: the adapter carries the gain on its own |
| adapter + aligned loss (b_adfw1) | 8.78 | 8.08 | 8.69 | 8.67 | 8.62 | **fail** vs the adapter (8.90): closed |
Near-shift accepts stay +0.02-0.03 above s250 for every adapter variant: the pipeline impostor run decides whether that costs anything.

## 21 Nov 17:15: CORRECTION, analyses read only merged files
`why_train.load` / `e1_bundle.load` read each tag's merged `<set>_exact.jsonl`; runs cut off before bench2's final merge left their frames only in `parts/`. Unmerged: s6_scr_inv 1,112 frames, exh4_tbf_0 831, exh4_tbf_2 819, exh4_tbf_0k 234 (ft_code/merge_gap.py; every other tag of the three-way / polarity comparisons complete). So the 17:00 three-way (2,119 frames) and the polarity screen (488 frames) were partial: **both provisional**. Merged now exactly as bench2 does (`cat parts/<set>_exact.*.jsonl`, only where no merged file existed); both analyses rerunning (stage5/threeway_1121b.txt, polscore_1121b.txt).
Held-out d1 (audit thread): lap_final13_g3 0.7972 vs lap_best 0.8164 (-0.0192, 14 better / 35 worse): the dev2-tuned pose additions do not transfer; no-fusion arm queued.
**Three-way, COMPLETE (4,000 frames: HyTES 2,283 / P4 296 / city1 473 / v5c7 948):** true bf at fit vs as-run mix: -0.0007 +- 0.0031 at f 1.0, fold-tuned -0.0050 +- 0.0040, wrong +1 (tie -> true bf). True bf at fit vs bf crop 640 x 480: **+0.0123 +- 0.0069** at f 1.0 (fold-tuned +0.0080 +- 0.0072), **wrong -11**. Decision unchanged: **true brute force at the fit canvas**.
**21 Nov 17:45 correction (audit thread):** the d1 numbers 0.8164 / 0.7972 were on `sets/d1` (double-undistorted images) with a self-drawn prior; invalid. Research-engine 0.9264 used `sets/d1raw` + `--prior-sc`. Valid d1 runs (d1raw + --prior-sc) queued for lap_best, lap_final13_g3, no-fusion, and the matcher arms.

## 21 Nov 19:20: E3 MatchAnything-ELoFTR CLOSED
Weights zju-community/matchanything_eloftr (Apache-2.0 per the model card, sha256 2f9fab3e87396a9d), transformers 5.24 in /scratch/yashm.iitp/pydeps_tf (installed offline; PyPI unreachable from PARAM). The port works (map vs shifted map 9,272 matches at the correct shift; thermal vs itself 6,541), but on real dev thermal-to-map pairs it returns 4-29 matches with no usable homography, at native size and through the official 832 x 832 processor alike. Closed without a full pair-level run (user, 21 Nov). Scorer kind `maeloftr` stays in hif_cmp.py.

## 21 Nov 20:00: E2 adapter-soup screen, DECIDED (fails the rule, narrowly)
Replay, 1,594 screening frames (HyTES 799 / P4 196 / city1 199 / v5c7 400), soup vs true-bf control exh4_tbf_*: fold-tuned **+0.0155 +- 0.0124** (bar scale f 1.5 / 2.0). At f 1.5: HyTES +0.0149, **P4 -0.0056, city1 -0.0060**, v5c7 +0.0777, wrong -10. Rule (PLAN_V4 E2, fixed): primary >= +0.005 AND no group < -0.005 -> **fails** (P4 and city1 just under). The gain sits in tuav v5c7 = areas s250 / the adapter trained on; on clean groups only HyTES gains. **Matcher stays s250.** The adapter's d1 / dev2 runs on the new base are report-only (no choosing on organiser sets). Softmax screen still running.
**Report-only, adapter on the new base (lap_final13_g3 + dem_gate_m 20), PARAM:** d1 base 0.9292 -> soup x1.0 0.9472 (2 wrong), soup bars x1.24 0.9480 (0 wrong), 9.02 checkpoint (swap_resnet_s1 s1500) 0.9508 (1 wrong); dev2 base 0.8464 -> 0.8470 / 0.8440 / 0.8480 (0 wrong each). Consistent with the screen: the adapter helps Thermal-UAV-like low-altitude thermal (d1 +0.02, v5c7 +0.08) and is neutral on the final camera (dev2) and slightly negative on P4 / city1. Recommendation: keep s250 (rule failed; neutral on the final camera); decision put to the user.

## 21 Nov 20:40: PRE-REGISTRATION (written before any of these runs start)
**User decision:** matcher stays s250 for now; new pose base = CURRENT_BEST.md (final arm + gated terrain height). Four tracks in parallel on PARAM (max 2 nodes, all 4 GPUs); nothing tuned on d1 / dev2; every d1 / dev2 run checked for timeouts.

### Track 1: clean adapter retrain
**Training data (exact):**
| source | split used | frames | exclusions |
|---|---|---|---|
| HyTES | Stage 0 `train` split, verified labels only (`HL.load_labels_v2(("train",))`, `ideaforge_hytes_finetune` frames) | 27,257 | the split already excludes every dev / test site cluster (66 clusters, >= 18.6 km apart; bench sites YoloCA, MeteorCrater, ControlledRelease, Agulhas, CanyonLands, FeedlotsSouth, Swartberg, ImperialCA, KirunaSE, FerraraIT ... are dev) |
| Thermal-UAV | `thermal_uav/ftlow/labels_fused.csv`, role train, kind good, minus areas city1 / village5 / city7 -> `stage5/tuav_labels_clean.csv` | 391 (city2 52, city3 11, city4 36, city5 25, city6 51, village2 119, village3 86, village4 11) | village5 and city7 = tuav_val dev areas (city1 has no training rows) |
| P4 | **none** | 0 | every P4 set (val300 / val80 / val220 / test300 / stress40 / imp300 / p4cmp) is the same 20 x 20 km Longmont area as the dev set P4_val300; a disjoint region needs a new NAIP / 3DEP / GLO-30 fetch (not done) |
Balance: HyTES : Thermal-UAV = 1 : 1 (`--p-tuav 0.5`); P4 absent (stated above). Thermal-UAV items render at 100-119 m (lowdata), so the HyTES draw keeps the 100-3,000 m range.
**Sensor augmentation:** `ft_code/sensor_aug.py` (radial vignette v ~ U(0, 2 v0), blur sigma ~ U(0, 2 s0) on the native frame), strengths per source fitted on CPU so the MEDIAN corner-minus-centre / SD and Laplacian / SD of augmented training frames match dev2's real frames (-1.745, 0.392; image statistics only, no labels or scores). Fitted values: see the next entry (fit_sensor_aug.py).
**Arms (identical except the base):** adapter only (`--swap resnet --swap-lr-mult 20 --freeze-coarse`, backbone frozen), lr 5e-5 cosine (warmup 200), 2,500 steps, batch 12 (accum 6), seed 0, checkpoints every 500, `--labels v2 --val none --tuav-val 0`, same data and augmentation. **A1** init = frozen stock MINIMA-LoFTR; **A2** init = frozen s250.
**Rules (fixed now):**
1. Pair level (dev pair set, stage2_report, cross-fitted bars): keep an arm only if its best checkpoint beats **s250bf by >= 0.10 pts/pair** (s250bf 8.14); the old adapter soup (8.96) is reported alongside.
2. Pipeline screen (1,600-frame subset, true brute force, control exh4_tbf_*, bars fold-tuned 0.8-2.0) for the better passing arm: **overall >= +0.005 and no group (city1, P4, HyTES) below -0.005**; clean groups (city1, P4, HyTES) reported separately from v5c7.
3. Only if 2 passes: d1 and dev2 on the new base (report only) + an impostor run; **adopt only with 0 new wrong answers and impostor false accepts <= the base's.**

### Track 2: E4 sub-pixel fine stage (second node, after the softmax screen)
Train on HyTES / P4 exact labels; offline test on the saved dev2 answers. **Rule: a live run only if the tilt error (frames >= 350 m) falls from 0.54 deg to <= 0.48 deg on both axes.** (P4 here is a test-geometry source only, not a dev-overlap question: E4's pass/fail is measured on dev2 answers' tilt, not on P4 accuracy.)

### Track 3: softmax screen (running)
Same screen rule as Track 1 rule 2; adopt only if it passes.

### Track 4: impostor run of the new base on dev2
`--negative` (search centre 5.5-7.5 km from the truth), 500 frames, engine 21c72f4, arm gate20: measured, no rule (it becomes the false-accept reference for every later adoption).
**Fitted sensor-augmentation strengths (fit_sensor_aug.py, 150 training frames per source, grid search, before any training):** HyTES v0 0.50, s0 0.25 (median vignette -0.664 -> -1.737, Laplacian / SD 0.480 -> 0.371; targets -1.745 / 0.392). Thermal-UAV (clean pool) v0 0.80, s0 0.50 (-0.227 -> -1.669, 0.817 -> 0.393; first grid's optimum sat on its edge at v0 0.6, so the grid was extended to 1.0). Launcher `ft_code/ft5_clean.sbatch` (= ft5.sbatch with LABELS = the clean Thermal-UAV file and these strengths), `train_clean.sh` (arm + pair scores). Arms started 21 Nov ~21:05: `cstk` (init stock MINIMA), `cs250` (init s250), pair22.

## 21 Nov 21:30: Track 2 (E4) set up, before any E4 result
- **Offline harness** `ft_code/e4_eval.py` (PARAM: `audit_1121/dev2/e4_eval.py`) = the audit's `pose_refine_q.py` on PARAM paths (482 dev2 dumps, the dev2 working map, GLO-30, truth-implied corrections fuse.json) + one variant per checkpoint. **Sanity check passed:** on PARAM it reproduces the audit's numbers line for line (shipped refined_distinct+dem 0.54 / 0.54 deg; grid 1.11 / 0.96, refined+dem 0.66 / 0.64).
- **E4 refinement:** MINIMA-LoFTR's fine stage run on the brute-force inliers themselves: coarse matches FORCED to the inliers (b_ids / i_ids / j_ids, corner-convention coarse points), each image padded top-left so its inlier points sit on 8-px multiples (query points carry the canvas offset 0-7 px, map points are on the grid), then fine_preprocess -> loftr_fine -> fine_matching; refined map point minus the pad. Quality variant `_q` keeps the 60 % with the lowest fine std (analogue of the shipped 60 % distinctiveness filter). A first version that let LoFTR make its own coarse matches gave tilts tens of degrees off (wrong cells) and was discarded before any run.
- **Training (E4):** `train_hif --init s250 --fine --freeze-coarse` (backbone and coarse frozen; fine_preprocess + loftr_fine trained), HyTES stage-0 verified train split only (exact labels; no P4 loader exists; P4 / Thermal-UAV not used), lr 5e-5 cosine (warmup 200), 2,500 steps, batch 12 (accum 6), seed 0. Checkpoints 1000 / 2500 evaluated.
- **Control:** s250's own (untrained-on-HyTES) fine stage through the same harness.
- Rule (pre-registered): live run only if the best E4 variant reaches <= 0.48 deg on both axes (frames >= 350 m).
- Queued on pair22 after the clean adapter arms (GPU 0: E4 train + eval; GPU 1: control eval). Base impostor run queued after the softmax screen on pair20.

## 21 Nov 21:20: Track 3 softmax screen: PASSES the rule
Replay, 1,594 screening frames (HyTES 799 / P4 196 / city1 199 / v5c7 400), b_attn s1500 (exact softmax, transformer retrained from s250) vs the true-bf control: **fold-tuned +0.0149 +- 0.0132** (f 1.0 / 1.5), wrong -5 (f 1.0) to -10 (f 1.5). Groups at f 1.0: HyTES +0.0006, P4 -0.0005, city1 +0.0045, v5c7 +0.0822; at f 1.5: +0.0054 / +0.0031 / -0.0035 / +0.0648. Rule (primary >= +0.005, no group < -0.005): **pass**. Clean groups (HyTES, P4, city1) are flat (within +-0.005); the gain is v5c7 (areas s250 trained on) and fewer wrong answers. Caveat: b_attn's own linear-attention control (lr5e5_noad) also gained on v5c7 at pair level, so part of this is the retraining, not softmax itself.
Next (pre-registered step 3): d1 and dev2 on the new base (report only), bars x1.0 (= the full-screen optimum on own dev, +0.0188), + a dev2 impostor run at the same 6-way parallelism as the base's; adopt only with 0 new wrong answers and impostor false accepts <= the base's. Queued on pair20 after the base impostor run.

## 21 Nov 21:45: Track 1 pair level (clean adapter retrain) and Track 2 control
**Pair level** (stage2_report, dev pair set; s250bf 8.14; old soup 8.96): `cstk` (adapter on frozen STOCK MINIMA, clean data + aug) 500 8.57 / 1000 8.76 / **1500 8.96 (+0.82 [+0.53, +1.19])** / 2000 8.91 / 2500 8.93; `cs250` (adapter on frozen s250) 8.57 / 8.66 / **8.88 (+0.75)** / 8.79 / 8.85. Rule (best checkpoint >= s250 + 0.10): **both pass**. Better arm = **cstk s1500** (= the old soup's 8.96, from clean data on a base that never saw Thermal-UAV, so its screen is clean on every group, v5c7 included). Near-shift accepts +0.031 (s250 0.010) remain the risk -> impostor run. Highest band (n 206): cstk1500 7.52 vs s250 6.35.
Next (pre-registered): pipeline screen of cstk s1500 on the 1,600 subset (true bf, control exh4_tbf_*), queued on pair22 (both GPUs).
**E4 control** (s250's own fine stage, forced on the brute-force inliers, offline dev2 harness, frames >= 350 m): 0.96 / 0.79 deg (quality-filtered 0.87 / 0.75) vs the shipped CFOG refinement 0.54 / 0.54. The untrained fine stage is worse than the hand-made refinement; E4 (fine stage trained on HyTES) must reach <= 0.48 on both axes. Training running.
**Track 4 (base impostor, dev2 --negative), PARTIAL:** 373 / 500 frames: 2 false accepts (0.54 %; one < 350 m, one > 1.5 km) + 14 leaks within 8 sigma. Incomplete because two slots resuming one tag wrote the same missing-frame list (`resume.sh` named it by tag only): parts r3-r5 repeated r0-r2's frames (harmless duplicates, merged away) and 127 frames never ran. Fixed (list named per call); completion queued (pair23, after pair20, resumes only missing frames).

## 21 Nov 21:50: Track 3 softmax: NOT ADOPTED (fails step 3)
On the new base (report only, PARAM): d1 0.9292 -> **0.9508** (+0.0216, 16 better / 3 worse, wrong 1 -> 0); dev2 0.8464 -> 0.8426 (-0.0038, 39 / 38, **1 new wrong answer**). Timeouts comparable (frames >= 26 s: d1 2 vs 1, dev2 3 vs 4; 0 tracebacks). Pre-registered adoption rule: 0 new wrong answers AND impostor false accepts <= base -> **fails on the dev2 wrong answer**; impostor run stopped (cannot change the outcome). Softmax stays out of the pipeline.

## 21 Nov 22:00: Track 2 E4: KILLED by its rule
Offline dev2 tilt test (frames >= 350 m, robust SD x / y): shipped CFOG refinement 0.54 / 0.54; s250 fine stage (control) 0.96 / 0.79 (filtered 0.87 / 0.75); **E4 s1000 0.97 / 0.79 (filtered 0.82 / 0.71); E4 s2500 0.95 / 0.80 (filtered 0.84 / 0.72)**. Rule: <= 0.48 on both axes -> **kill**. Check that training was real: vs s250, fine_preprocess changed 5.9 % (mean relative norm) and loftr_fine 3.5 %, backbone and coarse 0.0000; loss_f fell (0.35-0.72 early, down to 0.07 on batches). A HyTES-trained fine stage gives no better per-frame tilt than the untrained one, and both trail the hand-made CFOG refinement by ~0.3-0.4 deg: the learned fine level is not the route to better pointing here. The CFOG refinement stays.
**Track 4 complete:** base (final arm + gate 20 m) dev2 impostor, 500 frames, 0 tracebacks: **3 false accepts (0.60 %)** + 21 leaks within 8 sigma. This is the false-accept reference for adoptions (CURRENT_BEST.md updated).

## 21 Nov 22:10: softmax decision REVISED by the user (rule written before results)
Facts checked from the run files: the dev2 wrong answer of g20_attn is frame `e5a76a91c5...` (1,059 m), answered by the verify rescue (verify_accept) with 70 inliers, 3,192 m off; the base left it unanswered (fallback_guess). Softmax's pair-level 1 %-impostor bar is about s250's (63 / 61 vs 60 / 65), so this is not a threshold-scale effect: real extra false-accept risk, or one unlucky frame.
**Revised rule (user, 21 Nov):** one dev2 wrong answer alone does not reject softmax. Resume the stopped dev2 impostor run of g20_attn (`resume.sh`, 6 parts, same parallelism as the base's run, the node otherwise idle as for the base). **Adopt softmax if its false accepts are <= 3 / 500** (the base's 3 / 500); if > 3 / 500 it stays out. (Own-dev screen already passed: +0.0149 +- 0.0132, 5-10 fewer wrong answers; d1 +0.022 report only.)
**Optional attribution:** screen the linear-attention twin = lr5e5_noad at the SAME step as b_attn (s1500, pair 8.55), true bf, 1,600 subset, control exh4_tbf_*, same screen script. If it matches softmax (within the screen's CI and no worse on any group), prefer the twin (no attention-kernel change for Orin).
**Threshold recalibration** (inlier scale) applies to the adapter cstk (pair-level bar ratio ~1.24) if it passes its screen, not to softmax.

## 21 Nov 22:55: Track 1 clean adapter cstk s1500: PASSES the own-dev screen
Replay, 1,594 screening frames vs the true-bf control: **fold-tuned +0.0200 +- 0.0125** (f 1.30 / 1.15). At f 1.30 (full-screen optimum, +0.0225): HyTES +0.0126, **P4 -0.0036, city1 -0.0010**, v5c7 +0.0880, wrong -12 (f 1.0: +0.0186, wrong -9). Rule (primary >= +0.005, no group < -0.005): **pass**. All four groups are clean for cstk: stock base never trained on Thermal-UAV, training excluded village5 / city7, so the v5c7 gain is held-out evidence.
**Bar recalibration (own dev only):** screen optimum f 1.30 x the logged screen bars (138 / 179 / 179 / 307) = **179 / 233 / 233 / 399** = x1.238 of the pipeline's 145 / 188 / 188 / 322 (matches the pair-level ratio ~1.24).
Next (pre-registered step 3): d1 and dev2 on the new base (report only) + dev2 impostor (6 parts, node alone); adopt only with 0 new wrong answers and false accepts <= 3 / 500. Queued on pair25.

## 21 Nov 23:25: Track 1 cstk: NOT ADOPTED (fails step 3)
On the new base, bars 179 / 233 / 233 / 399 (own-dev recalibration), report only: d1 0.9292 -> 0.9396 (+0.0104, 15 better / 5 worse, 0 new wrong); **dev2 0.8464 -> 0.8340 (-0.0124, 36 / 46, 1 new wrong answer; > 1.5 km 0.751 -> 0.711, fold 5 -0.10)**. Timing: frames >= 26 s d1 10 (base 1), dev2 5 (base 4); median 4.0 / 3.6 s vs 2.7 s: the higher bars accept later, so frames search longer under the 27 s budget (a real cost, not an artefact). Rule (0 new wrong answers and false accepts <= 3 / 500): **fails** (dev2 new wrong answer; dev2 also lower). Impostor run stopped (cannot change the outcome). The adapter helps Thermal-UAV-like data (own-dev v5c7 +0.09 held out, d1 +0.01) but not the final camera (dev2).

## 21 Nov 23:40: softmax CLOSED; cstk retest at the base's bars (rule written before results)
**Softmax (b_attn), final:** dev2 impostor (`--negative`, 500 frames, 6 parts, 0 tracebacks) **31 / 500 false accepts (6.2 %)** (< 350 m 15, 350-1,000 m 11, 1-1.5 km 4, > 1.5 km 1) + 23 leaks, vs the base's 3 / 500. Revised rule (<= 3 / 500): **fails -> softmax stays out.** The linear-attention twin screen (e2_nad_h0 / h1) is stopped: nothing left to attribute.

**cstk rejection revisited (user, 21 Nov):** cstk vs base, bootstrap: dev2 -0.0124, 95 % CI [-0.031, +0.005] (includes 0; the new wrong answer is one frame); d1 +0.0104 [+0.0008, +0.021]. dev2 by band: < 350 m +0.002, 350-1,000 m +0.004, 1-1.5 km -0.037, > 1.5 km -0.039: the loss sits where pair level says the adapter helps most. Prime suspect: the bar recalibration (accept 145 -> 179) cutting correct high-altitude windows (often 40-140 inliers), not the adapter.
**Rule (fixed before results):**
- Arm `g20_cstk_b100` = g20_cstk with the base's bars 145 / 188 / 188 / 322. Justified on own dev only: the cstk screen at f 1.0 = +0.0186, also a pass.
- Run on d1 and dev2 (resume.sh, 3 parts each, engine_g1); timeout check; report the paired delta vs the base with a bootstrap CI and per-altitude bands.
- If dev2 is no longer negative (CI includes 0 or better, **no loss above 1 km**) and it adds **0 new wrong answers**: run its dev2 impostor (6 parts, node alone), adopt only if false accepts <= 3 / 500.
- If the > 1 km loss persists at bars x1.0: the adapter does not transfer to the final camera -> close it.
Nothing tuned on d1 / dev2.
**Result, cstk at the base's bars (g20_cstk_b100), paired vs base, cell bootstrap (1 km truth cells, 2,000 draws):** dev2 **-0.0090 [-0.032, +0.007]** (36 better / 42 worse; bands < 350 m +0.002, 350-1,000 m +0.007, **1-1.5 km -0.039, > 1.5 km -0.021**; 1 new wrong answer; frames >= 26 s 3 vs base 4); d1 +0.0182 [+0.0035, +0.040] (20 / 7; 0 new wrong; >= 26 s 1 vs 1). 0 tracebacks.
**Decision (rule above): the > 1 km dev2 loss persists at bars x1.0 -> the adapter does not transfer to the final camera: CLOSED.** The recalibrated bars only added search time (timeouts back to normal at x1.0); the high-altitude loss is the adapter's. It helps Thermal-UAV-like low-altitude imagery (d1 +0.018, own-dev v5c7 +0.09 held out), not dev2's camera above 1 km. Matcher stays s250; pipeline = CURRENT_BEST.md (final arm + gated terrain height).

## 21 Nov 23:58: why the adapter fails on dev2 above 1 km (analysis, user question "is it the training?")
- **Not under-trained:** pair level plateaus from s1500 (8.96 / 8.91 / 8.93 at 1500 / 2000 / 2500); coarse loss falls ~1.9 -> 1.1-1.6 then flat (log = one 2-pair micro-batch every 25 steps, 29 % all-impostor = 0 loss: noisy).
- **What fails (dev2, 191 frames >= 1 km, cstk_b100 vs base):** frames are not lost (none -> answered 3, answered -> none 1) and answers have MORE inliers (median 541 vs 417); precision is lost: 1 sigma -> 2 sigma 24 vs 18 back, 2 -> 4 sigma 8; error worse by > 0.5 sigma in 23 frames vs better in 11. Same answering window (96 frames): matched ground point moves median 6.6 m (p90 22 m), 13 worse / 4 better; different window (84 frames, 47 %): mean +0.18 sigma. Per-frame image tilt (fusion input), frames >= 350 m: x error 0.56 -> 0.65 deg (350-1,000 m), 0.68 -> 0.74 (>= 1 km), y unchanged, with 28-40 % more refined points.
- **Reading:** the adapter makes more but less sharply localised matches (its 3 x 3 context mixes neighbouring cells; pair-level near-shift accepts +0.03 said the same). Training composition adds to it: half the positives were 391 Thermal-UAV frames at 100-119 m (~19 views each), only ~3,700 positives above 1 km (NAIP / S2 maps, no PAN), and LoFTR's loss does not penalise neighbour-cell confusion.
- **Proposed test (not run):** one retrain, two arms: 1 x 1-only adapter (no neighbour mixing); 3 x 3 adapter + near-shift impostors (HIF_NEGN) + Thermal-UAV share ~20 %. Kill rule to fix before running: neither arm brings pair-level near-shift accepts down to s250's ~0.010 while keeping >= +0.10 pts/pair -> close the adapter route.

## 22 Nov 00:15: targeted adapter retrain (user: "yes, run it"), PRE-REGISTERED
Hypothesis (from the 21 Nov 23:58 analysis): the adapter trades localisation for matchability (3 x 3 neighbour mixing; near-shift confusions; half the data at 100-119 m).
**Arms** (both from frozen STOCK MINIMA, lr 5e-5 (adapter x20), cosine warmup 200, 2,500 steps, batch 12 (accum 6), seed 0, clean data split and dev2-fitted augmentation exactly as cstk):
- **A1x1** = cstk with a 1 x 1-only adapter (`--swap resnet1x1`, no 3 x 3 context; one change).
- **Bns** = cstk's 3 x 3 adapter + near-shift impostors (`HIF_NEGN=0.5`: half of all impostors are the same map just beside the footprint) + Thermal-UAV share 0.2 (`--p-tuav 0.2`).
**Code:** `swap_bb.Adapter(ctx=False)` for kind `resnet1x1`; both pipeline loaders (repo_bench, audit engine 4875be0) pick resnet1x1 when a checkpoint has no ctx weights (old checkpoints unchanged).
**Rules (fixed now):**
1. Pair level (dev pair set, cross-fitted bars): an arm passes if some checkpoint has **near-shift accepted <= 0.015** (s250 0.010, cstk 0.031) **and pts/pair >= 8.24** (s250 + 0.10); its candidate = the passing checkpoint with the highest pts. Neither passes -> **close the adapter route.** Both pass -> the lower near-shift rate goes on (tie: higher pts).
2. Own-dev screen (1,600 subset, true bf, control exh4_tbf_*, bar scale from the screen): primary >= +0.005, no group < -0.005.
3. d1 / dev2 on the new base at the screen's bars (report / veto): dev2 CI includes 0 or better, **no dev2 band above 1 km below -0.005**, 0 new wrong answers; then the dev2 impostor (6 parts, node alone): adopt only if false accepts <= 3 / 500.

## 22 Nov 01:30: user instructions (three items); statistics fixed: paired delta vs gate20, SPATIAL-CLUSTER bootstrap (score.py fold() cells (int(lat*111.32), int(lon*111.32*cos 27.1)), 4,000 resamples, 95 % percentile CI), per set and "above 1 km" pooled; bands description only. Frame-level bootstraps are not used for decisions.
**Item 1 (softmax) caveat added:** the 31 / 500 impostor result was assembled from 12 parts, some from the earlier stopped attempt under different load; a tenfold gap (vs 3 / 500) is beyond what timing explains. Out (rule <= 3 / 500). Twin screen stopped 21 Nov 23:40; no queued lines remain.
**Item 2 (cstk: adapter vs bar change), recomputed with cluster CIs (ops/cluster_boot.py):**
| arm vs gate20 | set | delta | 95 % cluster CI | above 1 km | above-1-km CI | new wrong |
|---|---|---|---|---|---|---|
| cstk bars x1.24 | dev2 | -0.0124 | [-0.0388, +0.0035] | -0.0377 | [-0.0864, -0.0014] | 1 (dc88dc...) |
| cstk bars x1.24 | d1 | +0.0104 | [+0.0024, +0.0194] | - | - | 0 |
| cstk bars x1.0 (g20_cstk_b100, run 21 Nov) | dev2 | -0.0090 | [-0.0358, +0.0084] | -0.0309 | [-0.0831, +0.0091] | 1 (dc88dc...) |
| cstk bars x1.0 | d1 | +0.0182 | [+0.0010, +0.0411] | - | - | 0 |
Timing x1.0: dev2 frames >= 26 s 3 (base 4), d1 1 (base 1); 0 tracebacks.
**Bar diagnostic (ops/bar_diag.py, same matcher, x1.24 vs x1.0, dev2 >= 1 km, 191 frames):** x1.24 worse on 5 frames (-27 points), better on 3 (+14); only **1** frame lost because x1.0's correct window had 145-178 inliers; only 1.1 % of x1.0's answering windows above 1 km fall in [145, 179) (median 537). **The bar hypothesis is refuted: the above-1-km loss is the adapter.**
**Decision (item 2 rule):** at x1.0 both dev2 CIs include 0, but **1 new wrong answer on dev2** (frame dc88dc..., 163 m off at 1,070 m vs the 142 m 8-sigma line: the same fragile near-boundary frame the audit final arm also got wrong) -> **not reopened; the feature-side adapter stays closed.**

### Item 3: adapters INSIDE the coarse transformer, 4 arms. Step 0 (code read, before any change)
- MINIMA `LoFTREncoderLayer.forward` (`$MINIMA_REPO/third_party/LoFTR_minima/src/loftr/loftr_module/transformer.py`): q = q_proj(x), k = k_proj(source), v = v_proj(source) (bias-free 256 -> 256, 8 heads); message = attention(q, k, v) (linear); message = merge(message) (256 -> 256); message = norm1(message) (LayerNorm); message = mlp(cat[x, message]) (Linear 512 -> 512, ReLU, Linear 512 -> 256); message = norm2(message); return x + message.
- **Insertion points (as specified, matched to this forward):** BNA-attn after `merge`, before `norm1`: message = message + up(GELU(down(message))); BNA-mlp after `mlp`, before `norm2`: same form. down 256 -> 64, up 64 -> 256 zero-initialised (step 0 == base exactly). New submodules `bna_attn`, `bna_mlp` per layer (keys contain `.bna_`; every base key unchanged); the layer's forward is patched to insert them.
- `train_hif.py`: coarse params train only if not `--freeze-coarse`; bottleneck params sit under `loftr_coarse.*` -> new clause `(a.bottleneck and ".bna_" in n)` and an optimiser group at lr x `--bna-lr-mult`. `export_sd` rewrites only `.lora_` keys -> `.bna_` keys pass through unchanged (no change). LoRA (`--lora 16`) merges into plain weights -> no loader change.
- Loaders: `hif_cmp` plain kind -> `hif_exp3.load` -> `match_minima.load_matcher` (the repo_bench copy on the scorer's PYTHONPATH); pipeline: repo_bench and audit-engine `match_minima`. Change: if the checkpoint has `.bna_` keys: build the base architecture, `arch_mods.add_bottleneck(model, 64)`, `load_state_dict(strict=False)`, print missing / unexpected (must be 0 / 0). Vendor arch_mods into the audit engine (commit on audit-final-1119).
**Common recipe** = cstk / cs250 exactly (ft5_clean.sbatch: HyTES stage-0 verified 27,257 + Thermal-UAV clean 391, --p-tuav 0.5, HIF_SENSOR_AUG_HYTES=0.5,0.25, HIF_SENSOR_AUG_TUAV=0.8,0.5, --labels v2 --val none --tuav-val 0, lr 5e-5 cosine warmup 200, 2,500 steps, batch 12 (accum 6), seed 0, checkpoints every 500; backbone and base transformer frozen).
**Arms:** `cbna_stk` / `cbna_s250` (bottleneck 64, lr x20, frozen STOCK / s250); `clora_stk` / `clora_s250` (LoRA r16 on q/k/v/merge, --lora-lr-mult 5, frozen STOCK / s250).
**Tests before training (results recorded):** (a) fresh add_bottleneck model == its base on 3 dev pairs; (b) without .bna_ keys every loader bit-identical (20-frame dev2 regression as for 21233ce); (c) 10-step smoke train saves / reloads with 0 missing / 0 unexpected, only .bna_ (or lora_) tensors changed.
**Rules:** pair level keep if best checkpoint >= 8.24 (report all four next to cstk 8.96 / cs250 8.88, stock-vs-s250 per type, top band, near-shift). Screen the TWO best passing arms (1,600 subset, true bf, control exh4_tbf_*, bars fold-tuned 0.8-2.0): primary >= +0.005, no group (city1, P4, HyTES) < -0.005; clean groups and v5c7 reported apart (v5c7 clean only for stock bases). Passing arms: d1 / dev2 on the new base at the screen's optimum bars AND x1.0, cluster CIs incl. above 1 km; the bar setting that goes forward is picked by the own-dev screen only; then dev2 impostor (6 parts, node alone); adopt only with 0 new wrong answers, false accepts <= 3 / 500, and the dev2 cluster CI not entirely below 0.
**Order / GPU:** implementation + tests (CPU / one GPU) -> 4 trainings (one per GPU) with pair scores -> screens of the two best -> d1 / dev2 / impostor; E6 (RoMa) on idle GPUs. Operational rules: no "|" in queue lines beyond the CMD| prefix; never sed -i a queue a running job reads; stagger resumes on one tag; private TMPDIR + skip finished runs; `lfs check osts` before submitting; impostor runs only on an otherwise idle node; never touch other sessions' jobs.
(Also in flight from 22 Nov 00:15: the targeted retrain A1x1 / Bns, trained; pair report computing; judged by its own pre-registered rule.)

## 22 Nov 02:00: targeted adapter retrain (A1x1, Bns): FAILS its rule -> feature-side adapter route CLOSED
Pair level (stage2_report on the 12 relevant cmp files; per-arm cross-fitted bars): s250bf 8.14 / near-shift 0.010; cstk1500 8.96 / 0.040 (correction: the earlier "0.031" was cstk's DIFFERENCE vs s250, absolute 0.040). **A1x1** (1 x 1-only): 500 8.15 / 0.032, 1000 8.39 / 0.026, **1500 8.40 / 0.020**, 2000 8.36 / 0.022, 2500 8.30 / 0.024. **Bns** (3 x 3 + near-shift impostors + Thermal-UAV 0.2): 500 8.83 / 0.036, 1000 8.79 / 0.028, 1500 8.93 / 0.032, **2000 8.95 / 0.038**, 2500 8.85 / 0.030. Random-impostor rates 0.008-0.012 for all.
Rule (near-shift <= 0.015 AND >= 8.24 pts/pair at one checkpoint): **neither passes -> the feature-side adapter route is closed.** Reading: dropping the 3 x 3 neighbour mixing halves both the near-shift rate (0.040 -> 0.020) and the gain (8.96 -> 8.40): the mixing is the source of both; near-shift impostors in training did not lower the rate.
**Item 3 tests (before any training), all PASS:**
- (a) fresh add_bottleneck(s250, 64) vs s250 on 3 dev pairs: coarse confidence max |diff| 0, matches 269 / 19 / 52 identical (mk0, mk1 equal).
- (b) without .bna_ keys the patched audit engine (6199946) is bit-identical: 20 dev2 frames (101-2,008 m) vs dev2_gate20, 0 differ (status, error, points), 0 tracebacks. (b2) the audit engine loads a bottleneck checkpoint in the pipeline: `BNA_LOADED rank 64 missing 0 unexpected 0` (3 frames, 0 tracebacks).
- (c) 10-step smoke trains (s250 base): bottleneck 64 trainable tensors / 0.53 M (= 8 layers x 2 x (256*64+64 + 64*256+256)), LoRA 64 / 0.26 M (= 8 x 4 x 16 x 512). Bottleneck checkpoint: 275 keys, 64 new (all .bna_), 0 base tensors changed, reload via the scorer `BNA load ... missing 0 unexpected 0`, 8 layers patched. LoRA checkpoint: stock key set (merged), exactly 32 tensors changed = q / k / v / merge of 8 layers.
- Fixes found by the tests: train_hif's in-loop check reloads checkpoints through MINIMA's strict loader -> skipped for bottleneck runs (as for swap); hif_cmp's plain kind uses full_v/repo_v4's loader -> new `hif_cmp.load_any` (bottleneck-aware, 0 / 0 check) used by the scorer and by test (c).
Trainings start now (4 GPUs); E6 (RoMa step B, partial, parts kept) paused for them per the user's order.

## 22 Nov 02:45: Item 3 pair level (stage2_report on the 23 relevant cmp files)
| arm (frozen base) | 500 | 1000 | 1500 | 2000 | 2500 | best | near-shift at best | 2500-3000 m band at best |
|---|---|---|---|---|---|---|---|---|
| cbna_s250 (bottleneck, s250) | 8.36 | **8.58** | 8.45 | 8.56 | 8.37 | 8.58 (s1000) | 0.030 | 8.10 |
| cbna_stk (bottleneck, stock) | 8.35 | 8.51 | **8.56** | 8.52 | 8.37 | 8.56 (s1500) | 0.024 | 8.32 |
| clora_stk (LoRA r16, stock) | 8.14 | **8.35** | 8.20 | 8.18 | 8.20 | 8.35 (s1000) | 0.012 | 7.90 |
| clora_s250 (LoRA r16, s250) | 8.27 | 8.27 | 8.19 | **8.28** | 8.26 | 8.28 (s2000) | 0.018 | 7.81 |
| reference cstk1500 / cs2501500 / s250bf | | | | | | 8.96 / 8.88 / 8.14 | 0.040 / 0.052 / 0.010 | 8.90 / 8.74 / 7.41 |
Rule (best >= 8.24): **all four pass.** Stock vs s250 base: bottleneck 8.56 vs 8.58, LoRA 8.35 vs 8.28 (no base effect). LoRA keeps near-shift accepts near s250's (0.012-0.018); bottlenecks raise them (0.024-0.030). In-transformer gains (+0.14 to +0.44) are below the feature-side adapter's (+0.82). **Screened (the two best passing): cbna_s250 s1000 and cbna_stk s1500.**
**CORRECTION (band label):** stage2_report prints its height-band columns sorted as text (100-300, 1000-1500, 2000-2500, 2500-3000, 300-500, 500-1000). The column cited since 21 Nov as the "highest band (n 206)" is **500-1,000 m**, not the top band. True top band 2,500-3,000 m (n 198): s250bf 7.41, cstk1500 8.90, cs2501500 8.74, swresb1500 8.81 (the adapter's high-altitude pair-level gain holds and is larger, +1.5). Entries above quoting "top band 6.35 -> 7.52" refer to 500-1,000 m.

## 22 Nov 03:20: Thermal-UAV orientation check (user question: "the 180 deg offset")
Conventions (code): dataset `yaw` = the frame's image-up azimuth. Pipeline sets (`thermal_uav/tu_meta.py`) store PS yaw = dataset yaw + 180 because the engine rotates by rec yaw + 180 (PS / d1 mount convention); the training renderer (`ftlow/code/lowlib.py`) rotates by the dataset yaw directly. Both end at heading = dataset yaw.
Empirical test (`ft_code/tuav_orient_test.py`, CPU): 20 clean Thermal-UAV TRAINING pairs (lowdata.make_pair, no jitter), s250 brute force, query as rendered vs rotated 180 deg (matches mapped back before scoring against the pair's truth): **as rendered: median 338 homography inliers, 19 / 20 correct (centre <= 3 m); rotated 180: 23 inliers, 0 / 20 correct.** The training pairs are oriented correctly; the eval set agrees (tuav_val city1 0.956, village5 night 0.982 are impossible with a flipped heading).

## 22 Nov 04:25: Item 3 screens (cbna_s250 s1000, cbna_stk s1500): BOTH FAIL -> in-transformer adapter route CLOSED
Replay, 1,594 screening frames (HyTES 799 / P4 196 / city1 199 / v5c7 400) vs the true-bf control exh4_tbf_* (`screen_e2.sh`, bars fold-tuned 0.8-2.0; group deltas re-printed to 5 decimals with `e1_bundle_prec.py`, output `ft_code/stage5/prec_1122.txt`).

| arm | fold-tuned primary (f A / B) | groups, fold-tuned bars (HyTES / P4 / city1 / v5c7) | screen optimum f | groups at optimum | wrong (f 1.0 / opt) |
|---|---|---|---|---|---|
| cbna_s250 s1000 | **+0.0057 +- 0.0103** (1.15 / 1.50) | +0.0061 / -0.0020 / **-0.0131** / +0.0260 (in-sample) | 1.15 (+0.0067) | +0.0096 / -0.0041 / **-0.00503** / +0.0245 | +0 / -4 |
| cbna_stk s1500 | **+0.0031 +- 0.0115** (1.30 / 1.75) | -0.0035 / -0.0020 / **-0.0186** / +0.0315 (clean) | 1.30 (+0.0064) | -0.0008 / -0.0041 / -0.0070 / +0.0395 | +1 / -5 |

Rule (primary >= +0.005 AND no group (city1, P4, HyTES) < -0.005):
- cbna_stk **fails** on the primary (+0.0031) and on city1.
- cbna_s250 passes the primary but **fails** on city1: -0.0131 at the fold-tuned bars, and -0.00503 (one frame of 199) at the screen optimum.

Reading: as with every adapter so far, the gain is Thermal-UAV v5c7. The clean groups are flat (HyTES) or negative (city1). No arm goes to d1 / dev2 / impostor runs; **s250 stays the matcher**; CURRENT_BEST unchanged.
Operational notes:
- 6 pipeline workers died of CUDA OOM: 8 workers on GPU 0 used 69-75 GB, and a Thermal-UAV FFT allocation of 1.3 GB tipped them over. Their frames were covered by reverse-order passes (`rev_missing.sh`, tags `*_h0r`) on the freed GPU 1, so coverage was complete (1,600 / 1,600 per arm; 1,594 also in the control).
- Use 7 workers per GPU next time.
- The auto-decision watcher checked coverage without the `_h0r` tags; it was stopped and the screens were started by hand with all three tags.

## 22 Nov 04:40: E6 (RoMa step B) resumed (user: "Yes, resume E6")
- Frames: 608 (the 308 never-matched + 300 random dev frames), arm `hif_roma_exh_e6`. 230 frames are already done in parts `e6_roma_a/b`; the 378 missing ones are split 4 ways into tags `e6_roma_r0..r3`.
- Jobs: pair36 + pair37, one per GPU; `lfs check osts` was clean before submitting.
- Rule (PLAN_V4, fixed before the run): **kill the RoMa/re-registration route if < 10 % of the never-matched frames become placeable.** Placeable is defined as in step B: a valid window within 2 sigma. References on the same 308: stock 6 %, N6814 soup 11 %. The 300 random frames are the sanity control.

## 22 Nov 06:50: E6 (RoMa step B) result: FAILS its rule -> RoMa / high-altitude re-registration route CLOSED
- **Result:** RoMa (MINIMA RoMa, exhaustive, `hif_roma_exh_e6`) places **23 of the 307 scored never-matched frames (7.5 %)**: a valid window within 2 sigma, all 23 with >= 138 inliers.
  - 1 of 308 is unscored. Even if it were placeable the share is 24 / 308 = 7.8 %.
  - Sanity control, the 300 random frames: 250 / 262 scored (95.4 %), the same as stock's 95 %.
  - References on the same 308 frames: stock 6 %, N6814 soup 11 %.
- **Rule** (kill if < 10 % of never-matched frames become placeable): **fails.** The verdict is decisive, since the 39 unscored frames are random-control frames apart from that 1. No matcher tried (stock, soup, RoMa) places more than about 11 % of these frames, so the high-altitude loss has no matcher-side lever.
- **Incident:** at about 06:30 the shared account yashm.iitp went over its /scratch hard quota (2.25 TB used vs a 2.0 TB limit).
  - 12 E6 workers died with EDQUOT and pair37 was cancelled.
  - Scoring used `ops/stepb_parts.py`, which reads the parts directly and writes nothing.
  - Until usage drops below 2 TB, no job on this account can write.

## 22 Nov 14:30: adapter retrain with new real-thermal data (`adapter_new`): setup and rules, written before any run
**Goal (user):** test the feature-side adapter properly, on both bases (frozen stock = cstk recipe, and frozen s250 = cs250 recipe), with the best data available. Outputs: `hif_fine_v1/adapter_new_1122/`; code: `ft_code/adapter_new/`.
**Facts checked before writing the rules:**
- **Step 0 done:** the e6_roma merged files were rebuilt from parts. The quota failure had left 0-byte merged files, which `merge_tags.sh` skips. Result: 569 rows, as scored.
- **hif_best (step 1b), 827 rendered lines, 9,476 frames.** Only 44 lines (600 frames) have a satellite map, i.e. they are segments of `ideaforge_hytes_finetune`.
  - 503 of those 600 frames are in stage-0 TRAIN segments: re-renders of ground cstk already trained on.
  - The other 97 are in stage-0 dev/test and are excluded.
  - So 1b adds **no new ground** and is not used.
  - Maps for the map-less lines (not fetched, user's OK needed) would add:
    - 1,114 frames on new sites (240 at 1 km and above);
    - 6,235 near existing train sites (848 at 1 km and above);
    - 1,459 frames near dev/test, which stay excluded.
  - Inventory: `adapter_new_1122/hifbest_inventory.json`.
- **boson_real train (step 1a): 27,532 frames, one desert strip (UAE, 24.2 N 55.1 E), 155-290 m, real FLIR Boson at night.** Stored as 8-bit after a 1-99 % stretch and CLAHE. The map is the v3 ortho at 1 m with a modelled NIR band.
  - **Newly checkable frames at 1 km and above: 0 by construction.** This run cannot add data in the band where cstk failed (dev2 1 km and above). It only tests whether real-sensor data improves transfer in general.
  - Band mapping: we use the Merged-Split fake-pan copy `maps/boson/ref.tif` (1 m, EPSG:32640; (70R + 60G + 70B + 110NIR + 50RE) / 360 restricted to the bands present, then a 1-99 % stretch, per the README). The same map file is used for eval, so train and eval see the same map rendering. hiflib's 4-band PANW is not used for boson.
**Step 1a pilot (CPU), before labelling all 27,532 frames:**
- 300 boson train frames, evenly spaced along the sorted strip. CFOG (polarity-free, model-free) registration of the north-up query at the frame's native gsd against the pan map resampled to it: +-20 px translation, rotation grid +-6 deg, scale 0.95-1.05.
- Checked frame = best / second peak >= 1.2 AND within 5 px of its block's median shift (block = Merged-Split `site`, v3's strip blocks). Convention check on the same frames: the yaw + 180 rendering must give a clearly lower checked share; if not, the heading convention is unproven and the pilot fails.
- **Pilot kill rule:** checked share < 10 % (projected < ~2,750 of 27,532, close to the 2,000 gate before near-duplicate thinning) -> boson is not training-grade -> **stop: "no usable new data"**, no training.
**Step 1c hold-outs:** Merged-Split eval/test boson blocks and Thermal-UAV village1 are never used. Any frame within 18.6 km of our own dev sets or of d1/dev2 positions is excluded (positions only). Thermal-UAV stays at the 391 clean rows.
**Step 1d gate:** >= 2,000 newly checked boson frames after near-duplicate thinning (frames > 70 % overlap with a kept frame dropped). Plus `stage0_pairs.py`-style end-to-end check on 400 rendered boson training pairs: median <= 1 px and <= 2 % of pairs > 8 px. Otherwise stop.
**Step 2 arms (only if 1d passes), 4 GPUs:**
- `cstk_new` = cstk's exact recipe (`train_clean.sh`): `--init stock --swap resnet --swap-lr-mult 20 --freeze-coarse --labels v2 --val none --tuav-val 0 --lr 5e-5 --sched cosine --warmup 200 --accum 6 --bs 12`, 2,500 steps, checkpoints every 500, `HIF_SENSOR_AUG_HYTES=0.5,0.25 HIF_SENSOR_AUG_TUAV=0.8,0.5`.
- `cs250_new` = the same with `--init s250`.
- Only change: boson as its own source at a fixed 25 % of draws, `HIF_SENSOR_AUG_BOSON=0,0`. HyTES : Thermal-UAV stays 1 : 1 inside the other 75 %.
- Seeds 0 and 1 per base. The seed spread is the noise estimate. The exact command line goes into this report before submitting.
- Controls are the existing cstk s1500 and cs250 s1500 checkpoints; a control rerun only if the seed spread is large.
**Step 3 decisions, in order C1 -> C3 -> C2 -> C4 (C5 only if all pass):**
- **C1 pair level** (stage2_report on dev_pairs.pkl, bands mapped by label). Pass if the best checkpoint of BOTH seeds has:
  - >= 8.24;
  - near-shift accepts <= 0.040;
  - no band at 1 km and above more than 0.10 below the same base's old adapter (cstk1500 / cs2501500).
- **C3 own-dev screen** (`screen_e2.sh`, 1,600 subset, true bf, control exh4_tbf_*, bars fold-tuned 0.8-2.0). Pass:
  - fold-tuned primary >= +0.005;
  - no group (city1, P4, HyTES) below -0.005, at 5 decimals, at both the optimum and the fold-tuned bars;
  - HyTES frames at 1 km and above not worse than the same base's old adapter, paired.
  - v5c7 is reported apart, and is not clean for the s250 base.
- **C2 real-thermal held-out** (true bf, hashed prior, NADIR_PRIOR_M=1000, Merged-Split fake-pan maps, scored with alt_true): village1 (1,016 frames) and 1,000 random boson_strip_eval frames. Run for s250, the old adapter and the new arm. Pass:
  - new arm vs s250, cluster-CI lower bound >= 0 on each group;
  - beats the old adapter on the pooled real groups, paired.
  - Limit: both groups are at 150-300 m, so C2 tests real-sensor transfer at low height, not the failure band.
- **C4 own-dev impostor:** an exhaustive impostor run of the new arm and of s250 (same frame set as imp_base), started only when an arm reaches C4. Pass: false accepts <= s250's on both folds.
- **C5 d1/dev2** (report / veto) as in the item 3 rules, plus: the dev2 above-1-km cluster CI must not lie entirely below 0. This replaces a per-band point veto (bands are description only); raised with the user.
**Stop conditions:** quota (> 1.95 TB) or access failure; pilot or 1d fails; C1, C3, C2 or C4 fails. Report and start nothing further without the user's OK.

## 22 Nov 15:20: adapter_new step 1a pilot PASSES; thinning projects below the 1d gate; STOPPED on quota
**Pilot** (300 boson train frames, evenly spaced; `adapter_new_1122/pilot_{asis,flip}.jsonl`; `ft_code/adapter_new/boson_cfog.py`, `pilot_read.py`):
- **As built:** 85 frames have best / second >= 1.2; **74 checked (24.7 %)**.
  - Block median shifts are 0.0-1.8 m east / north (one block -4.3 m, with n = 2), consistent with v3's label_err of 2 m.
  - Checked frames: |shift - block| median 1.2 px; rotation 0 deg on 70 of 74; scale 1.00 on 72 of 74.
- **yaw + 180:** 2 checked (0.7 %), with scattered shifts of 9-37 px.
  - The heading convention is confirmed.
  - Caveat: ratio >= 1.2 alone is NOT discriminative on boson (180 of 300 flipped frames pass it). The block-consistency test does the work, and its chance rate is ~1 %, so ~96 % of checked frames are real alignments.
- Rule (>= 10 % and flip clearly lower): **PASS.**
**Near-duplicate thinning** (rule of 14:30, `boson_thin.py`; position-only, > 70 % footprint overlap with a kept frame dropped; footprint side median 392 m): 27,532 -> **2,448 distinct footprints (8.9 %)**.
- Projected checked after thinning = 2,448 x 0.247 ~ **605**, below the 1d gate of 2,000.
- Without thinning (the user's original gate) the projection is ~6,800.
- Reading: boson is one desert strip flown many times. It holds ~2,400 distinct views (all 155-290 m), and the thinned count says its information is far below its raw frame count. Heading varies between passes (consecutive frames 201 deg vs 85 deg), so position-only thinning undercounts distinct training pairs somewhat. That is a judgement call, put to the user; the rule is not changed here.
**STOP (quota):**
- PARAM usage rose from 1.86 TB at 14:58 to **2.121 TB at 15:18** (limit 2.147 TB; stop rule 1.95 TB). The growth is not from this work: `adapter_new_1122` holds 393 KB.
- The thinned-frame CFOG job (810486) was cancelled at start. Nothing else of ours is running.
- Not yet on PARAM: the hiflib / train_hif boson source (`--p-boson`, `HIF_BOSON_ROWS`, `HIF_SENSOR_AUG_BOSON`), written locally. Defaults are unchanged, so old recipes are bit-identical (no extra RNG draw when p_boson = 0).

## 22 Nov 15:40: user decision on the 1d gate
User: "Count all frames". The 1d gate counts **all checked boson train frames**, without near-duplicate thinning: >= 2,000 checked frames, plus the 400-pair end-to-end check. Thinning is dropped from the gate; the distinct-footprint count (2,448) is still reported as description. Next, once quota (< 1.95 TB) and SSH allow: CFOG on all 27,532 boson train frames (2 nodes), then the pair check.

## 22 Nov 19:00: adapter_new: labelling all boson frames; exact training commands (written before submitting)
- **Quota and access:** quota 1.923 TB at 18:24 (< 1.95). CFOG on all 27,532 boson train frames is running in 2 shards (jobs 810528 / 810529, GPU-partition nodes used for CPU; the cpu queue is ~2 days).
- **Hold-out check (1c):** the nearest own-dev / report / dev2 position is 1,666 km from the boson strip, so no frame is excluded.
- **Pipeline checks on the pilot rows** (74 checked):
  - `boson_labels.py` builds the rows; `hiflib` makes boson pairs (`load_boson`, the BOSON map, per-source aug).
  - `boson_paircheck.py` on 24 rendered training pairs: remaining shift median 0.32 px, 0 > 8 px.
  - This is the code check only; gate 1d is decided on 400 pairs from the full rows.
- **Code changes** (hiflib / train_hif, cluster copies backed up as `*.bak_boson`; defaults unchanged): `--p-boson`, `HIF_BOSON_ROWS`, `HIF_SENSOR_AUG_<SRC>` per source.
- **Training commands**, `ft_code/adapter_new/train_new.sh RUN INIT SEED`, one GPU each, 4 runs:
  - `cstk_new_s0` / `cstk_new_s1`: INIT `stock`.
  - `cs250_new_s0` / `cs250_new_s1`: INIT `/scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt`.
  - Each runs `train_hif.py --labels v2 --val none --steps 2500 --val-every 500 --bs 12 --workers 20 --init INIT --tuav-val 0 --lr 5e-5 --sched cosine --warmup 200 --accum 6 --seed SEED --swap resnet --swap-lr-mult 20 --freeze-coarse --p-tuav 0.5 --p-boson 0.25`.
  - Environment: `LABELS=stage5/tuav_labels_clean.csv HIF_SENSOR_AUG_HYTES=0.5,0.25 HIF_SENSOR_AUG_TUAV=0.8,0.5 HIF_SENSOR_AUG_BOSON=0,0 HIF_BOSON_ROWS=adapter_new_1122/boson_rows.csv`.
  - Then `hif_cmp.py` pair scores of every checkpoint into `stage6_new/`.
- **Old controls:** cstk (stock) and cs250 (s250), seed 0, otherwise the same recipe without boson. The pair-level comparison is new vs old on the same base.

## 22 Nov 19:40: adapter_new gate 1d PASSES -> training submitted
- **Boson CFOG on all 27,532 train frames:** **6,943 checked (25.2 %)**, against the gate of >= 2,000 (user's count-all rule).
  - 8,630 frames reach ratio >= 1.2.
  - All 9 blocks contribute (112-1,681 each); block median shifts are 0.3-1.6 px.
  - By height: 150-200 m 2,602, 200-250 m 2,507, 250-300 m 1,834.
  - **0 frames at 1 km and above.**
  - Rows: `adapter_new_1122/boson_rows.csv`.
- **End-to-end check, 400 rendered boson training pairs** (298 with clear CFOG peaks): remaining shift **median 0.34 px**, p90 1.10, **0 % > 8 px**; unperturbed 0.29 px, perturbed metadata 0.41 px. Gate (median <= 1 px, <= 2 % > 8 px): **PASS**.
- **Training submitted:** 4 runs of `train_new.sh` as written at 19:00, two pair3 jobs with one run per GPU. Quota 1.924 TB.

## 22 Nov 19:50: adapter_new: which checkpoints go to C3 (written before any pair score)
- For each base that passes C1, ONE checkpoint is screened: the checkpoint with the highest pair score over both seeds and all saved steps. That makes two screens (stock, s250), one per pair of GPUs, on the same 1,600 subset as before.
- The C3 rule is unchanged. The "same base's old adapter" comparisons use the existing screens: cstk s1500 (e2_cstk_*) for stock. cs250 has no pipeline screen, so the s250 base is compared on the HyTES-at-1-km-and-above clause against cstk's screen as well, the only adapter screen on record.
- The workers-per-GPU cap of 7 applies (the item 3 screens used 8 and lost 6 workers to OOM).

## 22 Nov 20:45: adapter_new C1 (pair level): BOTH BASES FAIL -> stop
Source: stage2_report on 23 cmp files (`adapter_new_1122/s2r_new.txt`), homography, dev pair set. Bands are mapped by label.

| arm | best ckpt | pts/pair | near-shift | 1000-1500 | 2000-2500 | 2500-3000 m |
|---|---|---|---|---|---|---|
| cstk1500 (old, stock) | s1500 | 8.96 | 0.040 | 8.86 | 9.13 | 8.90 |
| cstk_new seed 0 | s2000 | 8.70 | 0.020 | 8.91 | 9.27 | **8.26 (-0.64)** |
| cstk_new seed 1 | s1000 | 8.82 | 0.018 | 8.90 | 9.37 | **8.62 (-0.28)** |
| cs2501500 (old, s250) | s1500 | 8.88 | 0.052 | 8.84 | 9.54 | 8.74 |
| cs250_new seed 0 | s1000 | 8.80 | 0.036 | 8.87 | **9.43 (-0.11)** | **8.51 (-0.23)** |
| cs250_new seed 1 | s1000 / s2500 | 8.76 | 0.022 / 0.024 | 8.77 / 8.93 | **9.32 (-0.22) / 9.30 (-0.24)** | **8.59 (-0.15) / 8.60 (-0.14)** |
| s250bf | | 8.14 | 0.010 | 8.22 | 8.71 | 7.41 |

Rule (both seeds' best >= 8.24, near-shift <= 0.040, no band at 1 km and above more than 0.10 below the same base's old adapter):
- Points per pair and near-shift pass for every run.
- **The high-band clause fails for both seeds of both bases** (2500-3000 m: -0.14 to -0.64).

**Verdict: C1 fails, so per the stop conditions no screen, C2 or C4 is run.**

Readings (description, not decisions):
- **Boson halves the adapter's near-shift accepts on the stock base:** 0.040 -> 0.018-0.020, CI vs s250 now touching 0. That was cstk's main pair-level risk.
- **On the s250 base the effect is smaller:** 0.052 -> 0.022-0.036.
- **The overall and top-band pair score drops by 0.1-0.6.** Boson takes 25 % of draws, so HyTES falls from 50 % to 37.5 % of training, and the dev pair set is HyTES only. The pair metric is in-domain for HyTES, so some of this drop is the measurement, not real-camera transfer.
- **Seed spread** (best checkpoint): stock 0.12, s250 0.04 pts/pair. Every new run is still +0.45 to +0.68 over s250bf, CI above 0.
