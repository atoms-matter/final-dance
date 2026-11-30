> **17 Nov audit note.** This file is history. Several tables still say "running" for items decided long ago (arms A/B/D, W1, W2, E1, abstention).
> The current config and its caveats are in CURRENT_BEST.md; every result tag's completeness is in REGISTRY.md; the live roadmap is the 17 Nov audit plan.
> Corrections: P4 is SYNTHETIC (rule-generated from NAIP), not real thermal, despite older files; canvas fit is a MIXED matcher (finding F1, STAGE1_REPORT.md).

# Fine matcher plan v3 (15 Nov 2026, night): audit, where we lack, what to do

Supersedes the evening re-plan. PLAN_STAGES.md stays the frame (0 data, 1 tools, 2 baselines, 3 mechanics, 4 decision, 5 training, 6 architecture,
7 final). Limits: at most 2 GPUs (running + queued), each near 100 %; every run has a reason and a decision rule fixed before its result.

## 1. Audit: mistakes and risks found in what we built or inherited
| # | finding | evidence | action |
|---|---|---|---|
| A1 | **CORRECTED (my first reading was wrong).** s250 = MINIMA + 250 steps on real Thermal-UAV (areas city2-7, village2-5); the HyTES flight list I found (CanyonLands ...) is the training set of the LATER HyTES fine-tunes (L, G), not of s250. So CanyonLands is clean for s250 and the stage-5 N models, and in-sample only for L-family checkpoints. The real issue is on the other side: **tuav_val is not "city1 only" as STAGE0_REPORT says: 950 of its 1,425 frames are village5 / city7 flights, areas s250 was trained on** (different flights, same ground) | PIPELINE_ANALYSIS_PLAN.md line 84; STAGE0_REPORT line 68; tuav_val file names (city1 474, village5 583, city7 367) | CanyonLands stays in dev (saturated at 1.000, harmless). tuav reported as city1 (clean) and village5 + city7 (s250 has seen the area) separately; CPU check of footprint overlap between these flights and the Thermal-UAV training flights. Matters for absolute numbers and for any stock-init arm; s250-family comparisons stay paired and fair |
| A2 | Locked test sites are NOT in s250's training | same list | the one-time test stays valid |
| A3 | KirunaSE and ImperialCA have raw truth with systematic offsets (0.92 and 0.32 sigma) | per-set mean error vectors | excluded from position conclusions |
| A4 | tuav "wrong answers" are real look-alikes, not truth errors | village5: correct frames within 1 m mean, wrong ones 60-1,000 m off in varied directions with 160-600 inliers | bars cannot fix them (600 inliers); context / relational evidence must |
| A5 | The saved veto model was fitted on the OLD canvas and on only 23 wrong answers with 10 features | stage1/accept_model_ne.json | refit after the canvas decision; also test a 3-feature model (rival ratio, agreeing windows, inliers / bar); adopt the smaller one unless the larger wins both folds |
| A6 | "Never matched" at high altitude is not fixable by mechanics | CFOG is unclear on 60 % of those frames; the coarse top-1 spot is > 8 sigma off on 271 of 276 of them; lowering the coarse-answer threshold loses points in every group | no more mechanics work on this class; only training / input changes, with a realistic upside of 0.02-0.03 |
| A7 | No single decision metric: tuav (1,425 frames) or HyTES (2,285) dominates depending on the pooling | - | section 2 |
| A8 | Nothing we are about to adopt has been checked for Orin time (canvas fit = larger windows, TensorRT plan fixed at 640 x 480; early exit off = more windows) | - | time gate by replay before adoption (E3) |
| A9 | Canvas-fit logging ran out of GPU memory on 1 frame (16 workers); one replay mismatch (two-pass vs gsd-retry order) is unexplained | exh3_fit shards 0 / 1 | later fit runs K=10; trace the mismatch before using replay for the fit decision |
| A10 | GPU utilisation fell to ~65 % because all workers walk the sets in the same order | usage.log | bench2.sbatch (rotated set order) is in use from shard 2 on; verify on its usage.log |
| A11 | Earlier result to respect: training against near-shift / look-alike negatives did NOT carry into the fine stage | FINETUNE_ROUNDS.md (R11) | do not repeat it in Stage 5 |

## 2. Decision metric (fixed now)
Primary = mean of three group means on dev: **real thermal (tuav_val; city1 also shown alone)**, **P4_val300**, **HyTES**.
Adopt a change only if: primary up with the paired-bootstrap CI above 0 on the pooled folds; no group below -0.005; wrong answers not up; truth-masked
impostor false accepts not up. d1 stays report-only (one report run for the finalists).

## 3. Where the points are, per group (current default, replayed logs)
| group | score | biggest losses | levers we have evidence for |
|---|---|---|---|
| tuav | 0.902 | wrong 0.042 (look-alikes), position 0.038, rejected 0.011 | canvas fit (preliminary +0.036, wrong 15 -> 8), early exit off (+0.010), veto |
| P4 | 0.850 | **position 0.140** (not investigated yet), rejected 0.010 | unknown: E2 |
| HyTES | 0.773 | never matched 0.135 (A6), position 0.04, rejected 0.03, coarse miss 0.02 | canvas fit small (+0.007 below 1,500 m); training (section 5) |
What we lack: (1) any work on position, the largest loss on P4 and second on tuav; (2) an Orin time check; (3) a clean metric (now fixed);
(4) training aimed at what the pipeline actually loses.

## 4. Experiments, in order
Running now (2 GPUs): exh3_fit shard 2 (last third of the canvas-fit logs); step B (stock / N6814 soup / RoMa on the never-matched frames + 300 random).

**E1. Canvas-fit bundle by replay (CPU, when shard 2 lands).** Why: preliminary +0.036 on tuav. On clean dev, folds A/B: canvas fit vs current
(each at bars re-calibrated on the other fold AND at fixed x1.30), pooled RANSAC threshold, early exit off, veto refit (10- and 3-feature).
Rule: section 2. Output: one bundle.

**E2. Position (CPU, existing logs).** Why: 0.14 on P4, 0.04 on tuav / HyTES, untouched so far. The logs carry both the ray and the PnP position
of every answer: compare per group, by altitude and tilt; error direction (along heading = height / attitude, random = matcher precision).
Rule: a position rule goes to the fold test only if it wins on both tuav and P4; otherwise position becomes a Stage 6 item (finer refinement).

**E3. Orin time gate (CPU).** Why: A8. Replay the bundle with every logged second multiplied by the Orin / A100 ratio (from the
ideaforge_orin_speed measurements) and count frames that pass 27 s and points lost. Rule: the bundle must keep >= 90 % of its gain at Orin speed;
otherwise drop its slowest part (early exit off first).

**E4. Confirmation (2 GPUs, about 1 h).** Plain pipeline runs of the bundle on dev (K=10) + truth-masked impostor run (bundle and baseline).
Rule: section 2 on real runs; engine veto decisions must equal the replay's.

**E5. Stage 5 training, only after E1-E4.** Screening on the validated 1,600-frame subset (16 min, 1 GPU per checkpoint), finalists on clean dev.
Arms decided by evidence, one change each, 2 at a time:
- if the bundle uses canvas fit: fine-tune at the inference canvas size (the weights were trained on 640 x 480 windows only)
- high-altitude data (> 1,500 m at 4-8 m/px) only if step B shows some matcher places >= 30 % of the never-matched frames
- real-thermal share fixed by the earlier finding (layer2+3, ~50-70 % tuav); init s250 AND stock (clean dev makes this comparison fair now)
- not repeated: near-shift / look-alike negatives (A11)

**E6. Beyond the current family (to avoid a local optimum), each a small controlled test first:**
- coarse-stage evidence in the veto (coarse z, rank of the answered spot): CPU, existing logs
- RoMa as a verifier of accepted answers only (one pair per frame), if step B shows it separates right from wrong: subset run
- finer position refinement (Stage 6) if E2 shows matcher precision is the limit
- multi-frame consistency (consecutive frames must agree with the flight path): the strongest lever against look-alikes, but only if the
  contest allows using earlier frames: needs the user's answer

**E7. Final.** Locked test once (maps already fixed), d1 report run, Orin timing on the board.

## E5 detail (16 Nov): long runs per the original Stage 5 design
Why: every earlier run used a constant lr, <= 2 k steps, and collapsed after ~500 steps (STAGE2_REPORT: N5 s750 / s1000 -0.47 to -0.65 pts/pair);
only 3-seed soups of step-250 checkpoints were trustworthy. The design's remedy (warmup + cosine decay + EMA, 10-30 k steps) was never run.
Code ready (train_hif.py, defaults unchanged): `--sched cosine --warmup N --ema 0.999` (EMA checkpoints saved beside the raw ones),
`--accum` for large canvases, run stops on > 1 % skipped steps.
**Canvas screen decided (16 Nov 05:30): C = 640 x 480** (640 x 704 +0.0007, rule not met). **Metric amendment for training arms:** real
thermal is judged on tuav city1 + P4 only, because village5 / city7 is in the Thermal-UAV training data (both soups: v5 / c7 +0.046, city1 ~0).
Data limit found: no P4 training data exists (only P4_val300 / P4_test300); the only real thermal for training is Thermal-UAV (100-320 m), whose
unseen area is city1. So a city1 / P4 gain cannot come from more real data: only from generalisation (synthetic thermal-like pairs = the
design's data engine, or another init). The clean value training has shown so far is HyTES (+0.012 to +0.016 for the 250-step soups).
Re-decide the first long-run pair when GPUs free up (after W1 / contrast): L2 (s250 init) is kept; L1 (stock init, same data) is swapped for
"L2 + synthetic pairs" if the synthetic renderer is ready by then, because only a data change can move city1 / P4.
Arms, after the canvas screen decides the training canvas (C):
- L1: N6 recipe (stock init, layer2+3 at 0.1 x lr, 40 % Thermal-UAV, v2 labels) at canvas C, 10 k steps, warmup 500, cosine, EMA 0.999;
  checkpoints (raw + EMA) every 2.5 k. Control: the 3-seed step-250 soup at canvas C. Question: does a stable long schedule beat the short soup?
- L2 (paired, 2nd GPU): the same with init s250 (plan design: several inits; clean dev makes it fair).
- Screening: EMA checkpoints at 5 k and 10 k on the 1,600-frame subset (14 workers), bars by fold replay, vs the control on the same frames.
- Rule: a long run replaces the soup only if primary >= +0.005 over it and no group < -0.005; if neither long run wins, the short soup stays and
  the next arms change data (synthetic pairs, pipeline-rendered pairs), not length.
- Cost: 10 k steps x 1-2 s = 3-6 h per arm on one GPU (2 arms in parallel), + 2 h screening per checkpoint.

## 4b. The matching window beyond 640 x 480 (added 16 Nov, user question)
**Facts.** LoFTR has no fixed input size: the backbone is convolutional (sides multiple of 8; 32 is safe) and the sine position encoding
covers up to 256 coarse cells = 2,048 px per side (MINIMA LoFTR_minima position_encoding.py, max_shape). 640 x 480 came from three places:
the training resolution of the checkpoints, the Orin TensorRT plan (built with a fixed 640 x 480 input), and the time budget. Canvas fit already
broke it on the query side (width 640, height up to 704): **+0.014, wrong 28 -> 16, confirmed by a real run.** Today the MAP side is still cut
into a grid of windows the size of the query canvas (a ~1,200 px crop -> windows at x = 0 / 560 and several rows), each matched separately.

| # | idea | why it could help | cost / risk | test and rule |
|---|---|---|---|---|
| W1 | **asymmetric windows: the map side = the whole crop in one call**, query at fit size | the look-alike class (tuav wrong answers, 60-1,000 m off with 160-600 inliers) is a context problem: one call sees the whole crop, so the true place competes with the look-alikes inside one matching instead of in separate windows; no seams between windows; compute about equal (1,200 x 1,200 = 22,500 coarse cells vs 4 windows x 6,720 at 640 x 672; linear attention is O(cells)) | more distractor cells per call can dilute match confidence; GPU memory; new engine window policy ("whole") | after the Stage 5 canvas screens: one exhaustive logged run on the 1,600-frame subset (canvas fit + whole-crop map side) vs exh3_fit on the same frames; bars by fold replay. Adopt by the section-2 rule + Orin time gate (E3 method). Decided BEFORE long Stage 5 training, because the training canvas follows it |
| W2 | train at the inference window sizes | the weights only saw 640 x 480 with the query cut off | none beyond training | running now (640 x 704 vs 640 x 480 soup, rule in STAGE1_REPORT); if W1 is adopted, train with map windows at crop size too |
| W3 | matching gsd instead of window size (adaptive_match_div: finer at low altitude, coarser at high) | window pixels = footprint / gsd: the real choice is how many metres per pixel LoFTR sees. Position error on tuav / HyTES tracks match strength; high-altitude never-matched frames sit at ~7 m/px | each value needs a logged run; gsd retry (x1.5) already covers "coarser" | only if W1 / W2 leave the high-altitude class untouched: a 2-value test (div x0.75, x1.33) on the high-altitude part of the subset |
| W4 | **Orin deployment of variable sizes** | canvas fit (adopted) and W1 cannot run on the current fixed 640 x 480 TensorRT plan | TensorRT dynamic shapes (one optimisation profile, min 640 x 480 / opt 640 x 672 / max = largest window) or a few fixed plans (640 x 480 / 608 / 704); dynamic profiles can be slower than a fixed plan | build and time on the board (needs board access): the E3 replay gate assumes the A100 / Orin ratio holds at the new sizes; this checks it. Must happen before the final choice (E7) |
| W5 | multi-scale query (pyramid) | robustness to height errors | x2-3 time; gsd retry already does one extra scale | not planned unless W3 shows a scale effect |

Order: W2 (running) -> W1 (next GPU slot after the screens) -> W4 when the board is available -> W3 only if needed.
**Results (16 Nov):** W2 (train at 640 x 704) +0.0007, not adopted; W1 (whole crop) -0.0086 / -0.015 tuned, REJECTED (weak true matches lose
mutual-NN status in the larger map image). The query side stays canvas fit, the map side a grid of query-sized windows.

## 4c. Audit of inherited settings (16 Nov): every fixed choice that shapes what LoFTR sees or how its output becomes a position
Rule from now on: an inherited constant is an assumption until a test or a hard limit (contest rule, hardware) says otherwise.
| setting | where it came from | questioned so far? | what could be gained | cheapest test |
|---|---|---|---|---|
| **positions from 8 px coarse cells only** (brute force = `NADIR_COARSE_ONLY`, no fine refinement) | brute force won on placement (METRICS_ALL: correct share) | **no, never on position**: one cell = 8 x gsd = 2.4 m on tuav but ~40 m at 5 m/px on high HyTES | the position loss (0.04 per frame on tuav / HyTES): accept with brute force, then refine only the accepted answer (LoFTR fine stage or a second match at a finer gsd around the answer) | **DONE 16 Nov (CPU, exh3_fit, 3,549 answered frames within 8 sigma, raw-truth sets and P4 excluded): the cell is NOT the limit.** Error = ~0.21 of a cell at 2-9 m/px (8.1 m median on 38 m cells, strong matches), error / sigma flat at 0.33-0.35 at every gsd, only 4-8 % of answered frames lose points to position; on tuav the error (2.8 m) exceeds the cell (2.4 m), so truth / metadata limit it there. Refinement would win < 0.01: not run |
| query 8-bit conversion: 1st-99th percentile stretch of raw16 | engine default | no | contrast on flat / hot scenes; CLAHE / local contrast normalisation exist in code as second-pass options only | pair-level first (dev pairs, s250): stretch vs CLAHE vs LCN as the PRIMARY input |
| map window = same size as the query canvas, grid over the crop | match_edm views | no -> W1 (section 4b) | context against look-alikes | W1 |
| crop side = 256 m + footprint | crop rule tile_footprint | partly: loss breakdown shows correct placements up to 864 m from a spot | coarse-miss class 0.013 | replay cannot test; only if W1 changes the crop use |
| RANSAC tolerance 8 px | brute force recipe | partly (3 px vs 8 px when bf was chosen) | position (tolerance x gsd) and inlier counts | logs hold the matches only for pooled fits: needs a subset run, after the refinement test |
| canvas fill = query median | engine | yes (fill mask, rejected: fill gets 4-6 % of matches) | - | closed |
| top-5 / fallback ranks 6-30 / bars | engine | yes (replay, Stage 3) | - | closed |
| 27 s budget, Orin, fixed TRT plan | contest / hardware | budget is a real limit; the fixed plan is not (W4) | - | W4 |
Order: W1 (next GPU slot) -> query 8-bit conversion at pair level (cheap, when a GPU is free for ~15 min) -> the rest by expected points.

## 5. What is closed (with the evidence), so we do not circle back
Window-agreement sum, bar re-scaling, median-of-windows position, lowering the coarse-answer threshold, similarity fit, ensembles, XoFTR,
near-shift training: all tested and rejected. Deadline / stage-order logic loses 0.001.

## 6. Coverage check against PLAN_STAGES.md (15 Nov night): what was missing here and is now added
| original item | state | action |
|---|---|---|
| 0.3 truth by a joint per-line solve (offset + attitude + height scale + time, several matchers) | done in a simpler form: per-line CFOG translation only; verified vs RoMa labels (0.99 px median). 35,359 "line-labelled" hard frames excluded; KirunaSE / ImperialCA left raw | before Stage 5: re-register the excluded hard frames and the two raw sets (CFOG + RoMa agreement), because training on high altitude needs exactly those frames |
| 0.4 Thermal-UAV in-sample check | was answered wrongly (A1) | overlap check, split reporting |
| 0.5 retrieval-mined impostors | not built | free now: the exhaustive logs hold every candidate the coarse stage proposed with its inliers; build the pair set from them before Stage 5 |
| 2 Efficient LoFTR baseline | not run | one pair-level run when a GPU is free (stock weights), only as a Stage 6 pointer |
| 2 Q3 share of matches on the rotation fill | not measured | match dump on the 1,600-frame subset, together with the fill-mask test |
| 3 scale ALL inlier settings (two_pass_min, verify T, rot_override, revoke) | only accept / fallback / centre / early exit were scaled | replayed now: verify T 20 -> 80 gives +0.001 on both folds and removes all 3 wrong verify answers -> into the bundle; two_pass_min no effect (two-pass answers 3 frames of 4,010; off = no change); gsd retry is worth +0.012 / +0.003, centre +0.003 / +0.001 (kept). rot_override / revoke: replay next |
| 3 mask the rotation fill | not run | one logged run on the 1,600-frame subset after the canvas decision (needs engine code) |
| 3 re-centre every accepted candidate | not run | same subset run, second arm; aimed at position on weak matches |
| 4 feature "inlier spread" | not in the model | add when refitting on the fit logs |
| 5 design (stock init, synthetic pairs, pipeline-rendered pairs, 10-30 k steps + EMA, WiSE-FT, L2-SP) | the 18 runs so far used s250 init, <= 2 k steps, no synthetic pairs | E5 follows the original design; WiSE-FT blends of each finalist |
| 6, 7 | not started | as planned |

## Stage 5 re-plan (16 Nov afternoon): fine-tuning done properly
What the evidence says so far: mechanics are nearly exhausted (only canvas fit helped; fill mask is being re-tested on full dev); training has
shown a clean HyTES gain (+0.012-0.016) but no clean real-thermal gain (city1 ~0, P4 mixed); village5 / city7 is in-sample for any arm with
Thermal-UAV data. Gap found: **every run trained LoFTR's standard loss, while inference is brute force (layer-8 cosine mutual nearest
neighbours, no confidence cut-off, no fine stage); the aligned loss (`--feat-w`, InfoNCE on layer-8 cosines + impostor margins) exists in
train_hif.py but was never trained.**
Arms, one change each, judged on tuav city1 + P4 (clean real thermal) and HyTES, screened on the 1,600 subset, finalist on full dev:
| order | arm | why | state |
|---|---|---|---|
| A | L1: cosine + warmup + EMA, 10 k steps, stock init | earlier runs collapsed after ~500 steps at constant lr | trained (0 skipped); EMA 10 k screen running, 5 k next |
| B | L2: same, s250 init | init question on clean dev | pair2 (with its 10 k EMA screen) |
| C | aligned objective (`--feat-w`) on the better of A / B | train what inference uses | after A / B |
| D | WiSE-FT blends of s250 and a fine-tuned model (a = 0.5 first) | keep s250's real-thermal robustness, add the HyTES gain; no training | blend s250 + N6814 built; screen in pair2 |
| E | P4-like synthetic data | the P4 +0.011 lead | only if C / D do not move P4 |
Rule per arm: vs its control on the same frames, bars by fold replay; adopt for the next step if city1 + P4 mean >= +0.005 or HyTES
>= +0.010 with city1 + P4 not below -0.005 and wrong not up; the finalist then needs the full-dev rule (section 2) and an impostor run.
GPU use: every job is a 2-GPU pair on one node (pair2.sbatch: two run queues side by side, one per GPU; bench2 now uses the GPUs Slurm
assigned); the gate submits a pair only when both GPUs are free. 1-GPU jobs could not share a node (node memory configured as 1M).

## Data facts found 16 Nov (change how results are read and what to train on)
- **P4 is synthetic, not real thermal** (thermal_uav/p4data/README.md): rule-generated from NAIP optical (2021 query, 2017 reference) with a
  3DEP lidar DSM over Longmont CO, camera f = 155 px (not the contest's ~200 px). Earlier reports call P4 "real thermal": wrong. The only
  real thermal in dev is tuav_val (Thermal-UAV, DJI M4T, Changsha); its clean part for anything trained on Thermal-UAV is city1. A generator
  exists (p4data/p4/gen_kit, P4_GENERATE_MORE.md), but data made over Longmont would be in-area for P4 val / test.
- **Thermal-UAV: train 8,115 / valid 1,425 / test 2,350 frames; training uses 505 labelled train frames (ftlow labels_fused.csv, kind good:
  331 day, 114 night, 60 fog).** The largest unused real-thermal resource. P2 (937 re-rendered Thermal-UAV frames) is test data: never train.

## Re-plan, 16 Nov evening (after the training diagnosis, the backbone test and the position diagnosis)
Where the current best (s250 bf + canvas fit, bars x1.05) loses, per frame of each group, and what can reach it:
| loss | size | lever | status |
|---|---|---|---|
| HyTES never matched | 0.132 (about 0.044 of the primary) | W3 matching gsd (coarser at high altitude); then high-altitude training data | W3 never ran: next |
| P4 position (boresight) | 0.131 (about 0.044) | mount / boresight correction | the real d1 camera has one too (0.6 / 0.9 deg; fixed correction +0.038 on d1, parked). Per-frame estimate: check first |
| tuav v5c7 wrong | 0.038 | abstention veto / rescue | dev + impostor runs in progress |
| HyTES / v5c7 rejected | 0.031 / 0.011 | abstention corroboration rescue | same runs |
| city1 / HyTES position | 0.037 / 0.032 | none found (sub-cell: no gain, round 11; windows agree to 2-3 m) | closed |
| training (more steps, more data, syn, soups) | all tie s250 within noise | - | closed until new data exists (high altitude) |
| backbone replacement (DINO, ALIKED, EfficientLoFTR) | all below s250 bf at pair level | - | closed |
Order:
1. Confirm what is close to shipping: x1.05 impostor run, abstention dev + impostor (running). Adopt abstention only if dev is up and false
   accepts do not rise.
2. Boresight, log-only checks (CPU, minutes): (a) oracle ceiling on P4 = logged ground point + TRUE look offset (truth.json); (b) is there a
   boresight signal in the logged PnP (regress true offset error on PnP - ray; shrinkage alpha on dev-A -> dev-B). If (b) is ~0, the per-frame
   estimate is dead (tilt / translation ambiguity) and the only route is a per-camera or per-flight correction: a USER / rules decision.
3. W3 on the high-altitude part of the screening subset: matching gsd x1.33 and x1.75 at high altitude (logged, replay with bars re-tuned).
   Decision: share of never-matched frames that gain a correct window; adopt if HyTES rises on both folds with no new wrong answers.
4. Only if W3 shows the matcher CAN place high-altitude frames at another scale: high-altitude training data (re-register the excluded frames).
5. Final: d1raw report, Orin timing, locked test sets once.
- 16 Nov 19:05, user: boresight correction stays OFF (no per-camera correction; boresight checks dropped).
- W3, coarser half closed from the logs (ft_code/why_gsd.py on exh3_fit, HyTES): the x1.5 grid windows find a correct window that x1.0 misses on
  1.5 % of frames < 1000 m and 0.0 % at 1000-2000 m and >= 2000 m; inliers fall by a third at x1.5. Above 2000 m 45 % of frames have no correct
  window at either scale (matching gsd median 7.3 m/px).
- W3, finer half queued (rpgpu030 GPU 0 after the L2 screen): arm hif_s250_bf_x130_fit_g075_exh (gsd retry x0.75 instead of x1.5, exhaustive) on
  the 615 screening-subset HyTES frames >= 1000 m (stage5/w3_hialt.txt). Decision rule, fixed now: worth a full test only if x0.75 finds a
  correct window where x1.0 has none on >= 3 % of frames >= 1000 m AND the replay (retry x0.75 in place of x1.5, bars re-tuned 0.8-2.0 on the
  other fold) raises HyTES >= 1000 m on both folds with no new wrong answers. Otherwise W3 is closed and high altitude is a data problem.
- 16 Nov ~22:30, user: the contest does NOT allow using earlier frames -> multi-frame evidence (E6, Stage 6) closed; every frame is decided alone.

## Run plan, 16 Nov 22:40 (user: a second node allowed, both GPUs at 100 %, EfficientLoFTR pushed down, other open ends first)
Rule per node: one CPU-bound pipeline run + one GPU-bound job per GPU pair.
| node / job | GPU 0 | GPU 1 |
|---|---|---|
| rpgpu005 / pair4 (to ~02:34) | ResNet-adapter screen -> W1 full-dev logs half 1 | abstention impostor -> W1 full-dev logs half 2 |
|   + overlap | polarity pair-level test (s250 on inverted query; both polarities) | |
| rpgpu028 / pair5 (to ~04:28) | WiSE-FT full-dev half 1 -> aligned-loss arm (adapter + --feat-w 1.0) -> score all new checkpoints | WiSE-FT full-dev half 2 |
|   + overlap | ablation: s250 retrained at lr 5e-5 WITHOUT adapter (is the +0.77 the adapter or the lr?) | |
Decisions this batch (rules fixed now):
- polarity: worth a pipeline screen if both-polarity matching beats s250 bf at pair level by >= +0.15 points per true pair overall or >= +0.5
  in a height band >= 2,000 m, with random / near-shift impostor accepts not up.
- ablation: if the no-adapter run matches the adapter run (within 0.15 points), the adapter is not needed (simpler engine, same TRT path).
- aligned loss: vs the adapter run at equal steps; screen it only if >= +0.15 points.
Next pipeline screens (CPU-bound, morning): RANSAC tolerance 6 / 12 px (4c), crop side + 128 m (coarse miss 0.021), polarity if it passes.
Pushed down: EfficientLoFTR fallback. Still to do before shipping: W4 (Orin dynamic shapes), d1raw report, locked tests.

## Order of focus, 16 Nov 23:30 (user: define a proper order, both nodes at max)
| prio | item | rule / next step | node |
|---|---|---|---|
| 1 | ResNet-adapter screen (s6_scr_swapres500) | screen rule (Stage 5) -> if pass: full dev (other 2,410 frames) + impostor | rpgpu005 GPU 0 |
| 1 | polarity screen (s6_scr_inv, pol_combo.py: second-look and max-inliers) | fold-tuned positive with CI, wrong not up -> full dev + impostor + Orin time check | rpgpu005 GPU 1 |
| 2 | WiSE-FT 50/50 full dev | both folds positive -> impostor run | rpgpu028 both GPUs |
| 3 | crop margin 1.5 screen (coarse miss) | fold-tuned positive, time cost acceptable | rpgpu005 GPU 0 after the adapter screen |
| 4 | GPU fillers: lr-only ablation (no adapter), aligned loss (--feat-w 1) | pair level vs the adapter run; matter only if the adapter wins | rpgpu028 |
| 5 | combine winners -> one dev run + one impostor run; W4 Orin timing (board); d1raw report; locked tests once | - | - |
| deferred | W1 full dev (veto: one-fold evidence, extra match per answer), RANSAC tolerance, EfficientLoFTR fallback | revisit only if time remains | - |
