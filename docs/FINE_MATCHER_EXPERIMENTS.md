# Fine-matcher experiments, 13–16 Nov 2026

This file covers every experiment on the fine matcher (MINIMA-LoFTR) from 13 to 16 Nov 2026. For each one it gives what was tested, how it was measured, the numbers, and the decision.

The detailed working reports stay in the experiment folder (`fine-matcher-2026-11-13/`): `METRICS_ALL.md`, `FINETUNE_ROUNDS.md`, `STAGE0_REPORT.md`, `STAGE1_REPORT.md`, `STAGE2_REPORT.md`, `PLAN_V3.md`. Code and logs are on the cluster under `/scratch/yashm.iitp/hif_fine_v1/` (`ft_code/`, `stage0/`, `stage5/`, `stage6/`). Pipeline results are under `/scratch/yashm.iitp/full_v/eval/results/hif_p_<tag>/`.

## Contents

1. [Current best and the headline result](#1-current-best-and-the-headline-result)
2. [Rules followed in every experiment](#2-rules-followed-in-every-experiment)
3. [Metrics: what each number means](#3-metrics-what-each-number-means)
4. [Data, ground truth and splits (Stage 0)](#4-data-ground-truth-and-splits-stage-0)
5. [Measurement tools (Stage 1)](#5-measurement-tools-stage-1)
6. [Fine-tuning rounds 1–5, 11, 12 (13–14 Nov)](#6-fine-tuning-rounds-15-11-12-1314-nov)
7. [Inside the matcher: brute force (rounds 6–8)](#7-inside-the-matcher-brute-force-rounds-68)
8. [Matcher comparison and the oracle (Stage 2)](#8-matcher-comparison-and-the-oracle-stage-2)
9. [Pipeline mechanics (Stage 3) and the decision layer (Stage 4)](#9-pipeline-mechanics-stage-3-and-the-decision-layer-stage-4)
10. [Training, Stage 5 (15–16 Nov)](#10-training-stage-5-1516-nov)
11. [Architecture, Stage 6: replacing the ResNet](#11-architecture-stage-6-replacing-the-resnet)
12. [Abstention layer](#12-abstention-layer)
13. [Diagnoses: why training does not help, and where position error comes from](#13-diagnoses-why-training-does-not-help-and-where-position-error-comes-from)
14. [Bugs found and fixed](#14-bugs-found-and-fixed)
15. [Where the remaining points are lost, and what is next](#15-where-the-remaining-points-are-lost-and-what-is-next)

---

## 1. Current best and the headline result

**Current best: s250 weights, layer-8 brute force, canvas fit, bars ×1.30 × 1.05.** The settings are accept 145, fallback / centre 188, and early exit 322. The arm is `hif_s250_bf_fit_x105`.

| step | what changed | measured gain |
|---|---|---|
| production (s250, LoFTR cut-off 0.2 + fine stage, bars 27 / 35) | baseline | d1 truth 0.869, d1 5 km 0.877, HyTES held-out 0.606 |
| **layer-8 brute force** (every mutual nearest neighbour, no fine stage, RANSAC 8 px) | matching | the largest single gain; pair level 0.877 → 0.948 correct |
| **bars ×1.30** | accept thresholds | d1 truth 0.920, d1 5 km 0.924, HyTES 0.683, tuav_test 0.950, wrong answers down |
| **canvas fit** (whole query on a 640 × up to 704 canvas instead of a 640 × 480 crop) | input size | full dev +0.014 (tuav +0.028, P4 +0.008, HyTES +0.006); wrong answers 28 → 16 |
| **bars ×1.05 on top of canvas fit** | keeps impostor false accepts under the baseline | replay +0.0124 ± 0.0070 |

**Confirmed by a real dev run (16 Nov, all 4,010 dev frames, `dev_best105`):**

| run | primary | tuav | P4 | HyTES | city1 | village5/city7 | wrong |
|---|---|---|---|---|---|---|---|
| canvas fit, bars ×1.30 (as logged) | 0.8545 | 0.9291 | 0.8557 | 0.7788 | 0.9583 | 0.9144 | 16 |
| **canvas fit, bars ×1.30 × 1.05 (current best)** | **0.8553** | 0.9279 | 0.8557 | 0.7824 | 0.9562 | 0.9138 | 15 |

The ×1.05 bars cost nothing on dev in the real run. The run's log shows 20 tracebacks: 10 map-tile reads cancelled at shutdown (asyncio "event loop is closed"). No frame was lost. Its impostor run (is the false-accept count really under 297?) is still running.

d1raw is report-only and was never used to choose anything:
- old default (s250 bf ×1.30): 0.9244
- current best: **0.9264**
- current best + abstention: 0.9284

Each step is one frame of 500.

Everything else tested was neutral or worse. Training and replacing the network are closed as levers for now; section 13 explains why.

---

## 2. Rules followed in every experiment

- **d1 is never used to choose anything.** It is report-only, and only d1raw is reported. Test sets are used once, at the end.
- **Every test has a reason and a decision rule fixed before the result.** The rule is usually: primary CI above 0, no group below −0.005, and wrong answers not up.
- **Choices are made on dev with cross-fitting.** Bars are tuned on dev-A and scored on dev-B, then swapped. Comparisons are paired frame by frame with a bootstrap stratified by group.
- **A result is checked before a decision is reported:**
  - **Scale check:** when a variant moves inlier counts, its bars are set on its own scale, not the baseline's.
  - **Mechanism:** a number in the data must explain the result.
  - A surprising result is treated as a test bug until shown otherwise.
- **Real thermal for training arms is judged on tuav city1 + P4.** village5 / city7 are in the Thermal-UAV training areas, so they are in-sample.
- **Seed-averaged soups only.** Single trained models scatter by about ±0.02 in the pipeline.

---

## 3. Metrics: what each number means

### Contest scoring

- **σ = √(8² + (3h / f)²) m.** It is about 8–9 m at d1 heights and about 19 m (median) on HyTES.
- **Points per answer:**

  | answer | points |
  |---|---|
  | within 1σ | +10 |
  | within 2σ | +6 |
  | within 4σ | +3 |
  | within 8σ | 0 |
  | beyond 8σ ("wrong") | −20 |
  | no answer | 0 |

- **Accuracy** = mean points / 10 per frame.

### Three kinds of measurement (never compare numbers across kinds)

| kind | what runs | score | use |
|---|---|---|---|
| Pair level | one query canvas vs one map window, fixed pairs | correct = accepted (inliers ≥ T, T at 1 % of impostors) and within 2σ; "pts / pair" uses the contest bands | quick ranking of matchers |
| Oracle | fine stage on one crop at the truth plus one crop 700 m beside it | contest points per frame, T at 1 % of wrong placements | comparing matchers without retrieval |
| Full pipeline | retrieval + fine stage + fallbacks (`run_local.py`) | contest accuracy, wrong answers counted | **all final decisions** |

**Pair-level scores do not predict real thermal in the pipeline.** On real thermal, the rank correlation (Spearman) between pair-level and pipeline scores is −0.21 (CI −0.64 to +0.41). On HyTES it is +0.79. So pair screening may only choose among HyTES directions.

### The primary dev metric (from 15 Nov)

- **Primary** = mean of the three group means: tuav, P4 and HyTES. Each group counts one third.
- **Groups reported:**
  - HyTES (11 sets, 2,285 frames)
  - P4_val300 (300)
  - tuav city1 (475; clean for s250)
  - tuav village5 + city7 (950; in-sample for s250)
- **± values** are 1.96 × the bootstrap SD. The pipeline is deterministic: a repeat run differs on 0 % of frames, so ± is sampling over frames, not run noise.
- **Wrong** = number of answers more than 8σ off.
- **Impostor runs** mask the truth (MASK = 1,000 m). A **false accept** is an accepted answer more than 1,000 m off. Answers within 1,000 m are leaks, not impostors (`imp_count.py`).

### Loss breakdown classes (`stage1_loss.py`)

For every frame that doesn't score +10, the lost points go to the first class that applies:

| class | meaning |
|---|---|
| wrong | answered more than 8σ off |
| position | answered 1–8σ off |
| coarse miss | the truth is in no candidate's crop |
| never matched | the truth is in a crop, but no valid window lands within 2σ |
| rejected | a correct window exists but is under its bar |
| decision | a correct window clears its bar but the chain didn't take it |

---

## 4. Data, ground truth and splits (Stage 0)

**Source.** The team's HyTES build has 128,457 frames from 204 flight segments over 80 sites, each segment with its own satellite map (NAIP 1–3 m or Sentinel-2 10 m). The frames are ray-traced from HyTES with exact pose.

**Ground truth was wrong by tens of metres and is now corrected.**
- **Measuring the shift:** every frame was registered to its map with CFOG, which is model-free and works whatever the thermal polarity.
- **Size:** the shift between the HyTES georeference and the map is a median 34 m per segment (p90 84 m, max 116 m), which is up to two 8 px cells.
- **Shape:** it's a pure shift (rotation 0.23°, scale 0.6 %) and constant along a flight line (no drift).
- **Checks on the corrected labels:**
  - against RoMa labels: median 0.99 px, 91 % within 2 px, 0 beyond 8 px
  - end-to-end training pairs: median 0.35 px, 0 beyond 8 px
  - per-line labels (no per-frame measurement): 10.7 % beyond 8 px, so **they are not used**
- **HyTES pipeline sets:** truth was corrected the same way (`_tc` sets). The `mt_` / `hif_` sets carried 25–110 m of truth error (1–2.8σ), which was confirmed independently against the 128k set to 1–3 m.
- **Map bug:** all 64 `mt_` maps were one copied MeteorCrater template. Every earlier `mt_` pipeline number is invalid. Maps for 6 dev sets were fixed (`_s0`).

**Splits** are by site cluster: sites closer than 15 km are merged, which also fixes two leaks between train and val/test.

| | train | dev | test |
|---|---|---|---|
| verified frames | 27,257 | 7,446 | 5,296 |
| sites / segments | 24 / 62 | 10 / 18 | 14 / 28 |

- The 35,359 frames with only per-line labels (mostly hard and high-altitude) are **excluded from training**.
- **Dev pair set:** 3,000 pairs. There are 1,500 true pairs (every height band; half with run-time metadata error) and 1,500 impostors (random, far on the same map, and 500 near-shift look-alikes).
- **Pipeline dev sets (16 sets, 4,010 frames):**
  - 11 HyTES sets
  - tuav_val (city1 474, village5 583, city7 367)
  - P4_val300 (synthetic NAIP + DSM, f = 155 px, about 1,000 m, with a simulated per-flight boresight error of 0.5–2°)
- **Folds:** dev-A / dev-B are fixed in `replay.fold_of`.
- **Report-only:** d1 (truth prior and 5 km prior), tuav_test, P4_test300.

---

## 5. Measurement tools (Stage 1)

| tool | what it does | validation |
|---|---|---|
| exhaustive log (`FineChain.exhaustive`) | after the frame's answer, logs every window: grid at the matching gsd for every rank, the gsd retry for the top-k, centre, two-pass, verify z, crop read times | answers with logging on are identical to the reference (1,085 / 1,085 and 1,490 / 1,500, the 10 being timing noise) |
| replay (`ft_code/replay.py`) | re-runs the chain's decision rules on the logs (bars, early exit, stages, deadline) | own config 2,585 / 2,585; **a config it was not logged with** (bars ×1.00 vs a real ×1.00 run) 2,584 / 2,585 |
| loss breakdown (`stage1_loss.py`) | the six classes above | — |
| screening subset | 1,600 frames (loss frames + random), for direction only | correlation 0.88 with full dev |
| `e1_bundle.py` | variant vs reference on the same frames, bars at fixed scales and re-tuned on the other fold | — |
| `imp_count.py`, `abst_cmp.py`, `w1_smoke.py`, `canvas_dist.py`, `why_*.py` | impostor counting, abstention identity check, smoke tests, diagnoses | — |

One logged run answers many questions: bars, early exit and similar settings are then chosen by replay, without new GPU runs.

---

## 6. Fine-tuning rounds 1–5, 11, 12 (13–14 Nov)

**Pair level, hif_val (400 true pairs; 1 standard error ≈ 0.013)**

| checkpoint | what | correct | ≥ 1000 m | T |
|---|---|---|---|---|
| stock | MINIMA-LoFTR | 0.703 | 0.606 | 20 |
| s250 | production (stock + 250 steps on Thermal-UAV) | 0.860 | 0.798 | 14 |
| G s1000 | stock + HyTES pairs + 40 % Thermal-UAV | 0.917 | 0.874 | 19 |
| I s1250 | G without rough "hard" labels | 0.938 | 0.904 | 23 |
| L s1000 (pick) | G + mined hard impostors | 0.935 | 0.909 | 19 |
| H, J, K, M, N | from s250 / fine head / impostors / CFOG labels | 0.930–0.935 | | 19–22 |

The blind test, run once, kept the order: L 0.993, s250 0.975, stock 0.873. The test pairs are easier than validation.

**Per-round findings:**

- **Rounds 1–2:** fine-tuning on HyTES gains +7 points at pair level, almost all above 1,000 m. Every variant ends within noise of the others. The impostor ceiling T rises from 14 to 19–23.
- **Round 3:**
  - Early exit from the coarse transformer (2/4/6 of 8 layers) gives zero matches.
  - A learned accept head is never better than the plain inlier count.
- **Round 4:** mined hard impostors gave no clear gain.
- **Round 5a:** the similarity fit doesn't change T, but gives better positions at pair level (+1.5 to +3). In the pipeline it was neutral, and −0.035 on P4, so it was **not adopted**.
- **Round 5b:** CFOG labels agree with RoMa's as well as LoFTR's do. As training labels they gave no gain.
- **Round 11:**
  - Near-shift negatives cut look-alike passes by a third at pair level, but the effect does not carry to the oracle (T 121 → 164).
  - Sub-cell positions: median error 0.35 → 0.30σ at pair level, but **no pipeline or d1-GPS gain** (dropped).
  - Ratio test, MAGSAC and dense correlation: no gain.
  - The low-altitude threshold won in the oracle and lost in the pipeline.
- **Round 12, accept-bar sweep for s250 brute force:**
  - **×1.30 is best:** d1 0.920, HyTES 0.683, tuav_test 0.950, wrong answers down. A frame rejected at top-5 is answered correctly by a later stage.
  - The s250 + L similarity ensemble was a candidate at 2× cost and was not pursued.

**Pipeline, rounds 11–12:**

| config | d1 truth | d1 5 km | HyTES held-out | YoloCA + Canyon | tuav_test | P4 |
|---|---|---|---|---|---|---|
| production | 0.869 (1) | 0.877 (0) | 0.606 (3) | 0.926 (1) | 0.917 (3) | 0.764 (1) |
| s250 bf ×1.00 | 0.900 (5) | 0.913 (2) | 0.674 (6) | 0.931 (3) | 0.938 (15) | 0.744 (6) |
| **s250 bf ×1.30** | **0.920 (1)** | **0.924 (0)** | **0.683 (3)** | **0.942 (2)** | **0.950 (4)** | 0.751 (4) |
| L bf | 0.920 (3) | 0.921 (2) | 0.659 (12) | 0.869 (7) | 0.930 (23) | 0.737 (5) |

(n) = wrong answers. The fine-tuned L makes 13× more confident wrong answers on tuav_test and 9× more on YoloCA. These are period-shifted look-alikes, so **fine-tuned weights are not more general**.

---

## 7. Inside the matcher: brute force (rounds 6–8)

**Pair level, similarity fit, correct / within 1σ:**

| matching | stock | s250 | L |
|---|---|---|---|
| shipped (cut-off 0.2 + fine stage) | 0.738 / 0.688 | 0.877 / 0.820 | 0.938 / 0.865 |
| cut-off 0.05 | 0.762 / 0.730 | 0.922 / 0.858 | 0.955 / 0.897 |
| **layer-8 brute force** (every MNN, no fine stage, RANSAC 8 px) | 0.752 / 0.735 | **0.948 / 0.930** | 0.955 / 0.930 |
| ResNet features only | 0.925 / 0.865 | | |

**Why brute force works:**
- On true pairs, 55 % (s250) of the correct matches have LoFTR confidence below 0.2, so the shipped cut-off discards them.
- The dual-softmax spreads probability over similar cells on repetitive ground, so a correct best cell can still get low confidence.
- RANSAC filters better than the cut-off.
- Brute force is also faster: 16–18 ms vs 29–31 ms per pair.

**Why the fine transformer isn't used:** brute force takes its answers from the coarse layer-8 matches. The fine stage, with the cut-off, was worse overall.

---

## 8. Matcher comparison and the oracle (Stage 2)

**Dev pair set (3,000 pairs, bars fitted on the other fold), points per true pair:**

| matcher | pts / pair | correct (2σ) |
|---|---|---|
| **s250 brute force** | **8.14** (sim fit 8.82) | 0.831 |
| L brute force | 8.19 | 0.840 |
| L | 7.81 | 0.811 |
| s250 (shipped) | 6.87 | 0.731 |
| RoMa | 6.0 | — |
| stock | 4.64 | 0.496 |
| XoFTR | 2.4–2.7 | ~0.31 |
| CFOG alone | 1.93 | 0.250 |

No ensemble helps. RoMa rescues 1.4 % of pairs, at the cost of more accepted impostors and +640 ms.

**Oracle (fine stage alone), points per frame (wrong answers):**

| matcher | d1 | HyTES | YoloCA | tuav_test |
|---|---|---|---|---|
| **s250 brute force** | **7.72 (0)** | 6.47 (9) | 7.02 (6) | **8.88 (8)** |
| L brute force | 7.26 (0) | 6.62 (8) | 7.38 (4) | 8.57 (8) |
| s250 shipped | 6.28 (1) | 5.05 (11) | 6.62 (2) | 8.11 (14) |
| RoMa | 3.63 (0) | 5.03 (3) | 6.97 (1) | 8.88 (0) |

RoMa is 20–35× slower and places only 67 % of d1 frames correctly even when every answer is accepted.

---

## 9. Pipeline mechanics (Stage 3) and the decision layer (Stage 4)

All of these were tested by replay or logged runs on the full dev set (4,010 frames) unless marked "subset".

| item | result | verdict |
|---|---|---|
| **canvas fit** (whole query) | +0.014 real run (replay +0.013); wrong 28 → 16 | **adopted** |
| bars ×1.05 under canvas fit | impostor false accepts 293 → 313 at ×1.00 (+20); ×1.05 brings them to ≤ 252 (computed); cost −0.001 | **adopted** |
| early exit off | +0.0002 ± 0.0043 | neutral, not adopted |
| verify threshold 20 → 80 | changes 2 frames | neutral |
| pooled RANSAC over windows | first test mis-scaled; on its own scale (2.5–6× bar) never better than no pooling | rejected: overlapping windows duplicate matches and non-containing windows add outliers |
| window-agreement sum | −0.002 to −0.010 after re-tuning | rejected |
| median position of agreeing windows | worse than the best window | rejected |
| re-centre each accepted candidate | tuav 0, P4 +0.002, HyTES +0.001 (28 better / 25 worse) | rejected |
| fill mask (drop matches on rotation fill) | subset +0.002 (P4 −0.0095); full-dev re-test running | under test |
| W1: whole crop in one LoFTR call (subset) | −0.009 (tuned −0.015); fixes 6 tuav wrong answers but loses position precision and weak dusk scenes | rejected |
| CLAHE as primary input | subset +0.007, **full dev +0.0025 ± 0.0044** | rejected (neutral) |
| LCN as primary input (subset) | +0.004, P4 −0.006 | rejected |
| PnP position instead of ray | 5.4–5.7σ median error vs 0.35σ | rejected |
| lower coarse-answer threshold | loses in every group | rejected |
| gsd retry ×1.5 off | −0.012 / −0.003 | kept on |
| **relational veto (Stage 4)** | +0.003 before canvas fit; after canvas fit +0.0003 ± 0.0011 (canvas fit already removed the look-alikes it caught) | dropped |
| low-altitude threshold | wins in the oracle, loses in the pipeline | rejected |
| cascade production → s250 bf | worse than s250 bf alone | rejected |
| E3 Orin time gate (replay clock ×1/×2/×3) | canvas fit gain holds: +0.0133 / +0.0144 / +0.0144 | passes; real Orin timing still to measure |

---

## 10. Training, Stage 5 (15–16 Nov)

**The base recipe** (N6 / N8 / N14):
- MINIMA stock init
- stage-0 labels (27k verified frames)
- 40 % Thermal-UAV
- coarse transformer plus ResNet layer2 / layer3 trained at 0.1× lr, batch norm frozen
- 250 steps, 3 seeds, soup

**How arms are screened:** with canvas-fit inference on the 1,600-frame subset, compared with s250 + canvas fit on the same frames.

| arm | vs s250 (canvas fit) or control | verdict |
|---|---|---|
| backbone layer2+3 soup (N6814), night of 15 Nov (×1.30 bars, full dev) | HyTES +0.010 ± 0.009, real thermal +0.016 ± 0.012 | the gain is on village5 / city7 (in-sample), city1 ≈ 0 |
| whole backbone, 40 % Thermal-UAV | real thermal −0.013 | rejected |
| canvas 640 × 704 for training vs 640 × 480 | +0.0007 ± 0.0095 | rejected; 640 × 480 weights carry to larger canvases |
| synthetic thermal-like pairs (30 %) | primary +0.003; P4 +0.011, city1 −0.008 | not adopted |
| **L1:** stock init, cosine + EMA, 10k steps | at the screen's bars −0.016; **re-scored with the wide bar range (×0.8–2.0): +0.009 ± 0.012 at ×1.5, fold-tuned −0.001 ± 0.011** | **ties s250** |
| L1, EMA at 5k steps | −0.000 ± 0.012; fold-tuned +0.002 ± 0.010 | ties s250 |
| N6814 under the wide bar range | +0.013 ± 0.010 (village5 / city7 +0.046 is in-sample) | ties on clean groups |
| L2 (s250 init, 10k), WiSE-FT 50/50 | running / being screened | — |

**Correction made on 16 Nov:**
- The screen first searched bars only over ×0.9–1.1 of each model's logged bar.
- L1 moved its inliers ×1.6 at the right place and ×1.9 at look-alikes, so its best bar was outside that range, and the first verdict ("L1 loses") was wrong.
- Every screen now uses ×0.8–2.0.

---

## 11. Architecture, Stage 6: replacing the ResNet

**Dev pair set (3,000 pairs), points per true pair, homography fit:**

| matcher | all | 100–300 m | 2,500–3,000 m | ms |
|---|---|---|---|---|
| **s250 brute force** | **8.14** | 8.62 | 7.41 | 38 |
| ResNet features alone (s250 = stock; s250 never trained its backbone) | 7.26 | 7.86 | 6.33 | 31 |
| EfficientLoFTR (MINIMA), thr 0.05 / 0.2 | 6.10 / 5.38 | 6.54 | 5.44 | 32–37 |
| ALIKED + LightGlue | 4.54 | 4.41 | 4.83 | 55 |
| DINOv2 tokens, coarse-stage recipe (value facet + thermal LoRA + centring + both polarities), LoRA / stock | 3.48 / 3.59 | 4.51 | 2.53 | 108–148 |
| frozen DINOv2 B / L patch features (block 9, last; ×1.75 input) | −0.57 to 1.08 | ≤ 1.63 | ≤ 0.74 | 26–91 |

**Which matcher finds the true pairs s250 brute force misses?** (same pair set; 1,044 true pairs; s250 brute force gets 853 right and misses 191; each matcher uses its own bar)

| matcher | finds, of the 191 misses | wrong accepts on those pairs | where it finds them |
|---|---|---|---|
| frozen DINOv2-B (block 9) | 0 | 6 | nowhere |
| DINOv2 tokens, coarse-stage recipe (thermal LoRA / stock) | 6 / 3 | 3 / 1 | scattered |
| ALIKED + LightGlue | 17 (8.9 %) | 2 | 11 of 17 at ≥ 2,000 m |
| **EfficientLoFTR (MINIMA), thr 0.05** | **25 (13.1 %)** | 5 | 15 of 25 at ≥ 2,000 m |
| all the others together | 39 (20 %) | | |

DINO finds nothing s250 misses, and its wrong accepts equal its right ones. Its useful place is the coarse stage (its tokens carry weight 2 in the place ranking) and the abstention layer's corroboration vote, where it is already used.

EfficientLoFTR and ALIKED find pairs at the heights where s250 loses most (2,000–3,000 m, the high-altitude never-matched class). Pair-level results have predicted the pipeline poorly before, and the earlier "can any matcher place the 308 never-matched frames" check (stock, the N6814 soup, RoMa) never included EfficientLoFTR. So this is a lead to test in a logged run, not a result.

**Verdict: nothing beats s250 brute force, and frozen DINO cannot replace the ResNet.**
- The DINO code was verified first: a map matched against itself recovers a known shift to within 0.4 px.
- The coarse stage's DINO works because of its recipe (template correlation of the whole token grid), not per-point matching.
- The coarse tokens can't be reused at fine scale: they are about 7 m per token.

---

## 12. Abstention layer

**Source:** MVP_Orin `abstention-best`, merged into the pipeline (`nadirx/final_rules.py`, `abstain/*`). It's off by default.

**What runs:** only the corroboration rescue.
- A frame left unanswered gets its best fine place (≥ 12 inliers) when the six coarse rankers' soft vote reaches T = 1.652.
- At least 2 ranker families must agree, with a look-alike limit of 0.7.
- The branch's attitude-from-match change is excluded: it's a separate fine-stage change.

**Checks:**
- Branch unit tests pass.
- Identity: 499 / 499 frames with no rule fired give the same answer with and without the layer.

**d1raw (report-only):** 0.9264 → 0.9284. The rule fired on one frame, a correct rescue at 4.5 m.

**Adoption needs** a dev run and a truth-masked impostor run, with and without the layer. Both are running.

---

## 13. Diagnoses: why training does not help, and where position error comes from

### Why more training and more data don't raise the score

(`why_train.py`, `why_loss.py`; same 1,600 frames)

| group | frames with any correct window: s250 / trained arms | AUC (correct place beats best look-alike) |
|---|---|---|
| HyTES | 0.772 / 0.774–0.782 | 0.98 |
| P4 | 1.000 / 0.995 | 0.99 |
| tuav city1 | 0.995 / 0.995 | 1.00 |
| tuav village5/city7 | 0.990 / 0.990 | 0.99 |

1. **No trained model finds more places.** The biggest loss (HyTES never matched) needs high-altitude frames that the training data doesn't contain: the excluded per-line-labelled frames.
2. **Where the place is found, s250 already separates right from wrong almost perfectly** (AUC 0.98–1.00).
3. **What's left on real thermal is position error.** Trained arms only move frames back and forth across the 1σ line.
4. **The in-training check can't see pipeline effects.** It runs the matcher in its shipped mode (cut-off 0.2), not brute force, on village5 / city7 frames (the same flights as training), and counts inliers of true pairs only.

### Loss per frame for the current best (all dev frames)

| group | never matched | position | rejected | coarse miss | wrong |
|---|---|---|---|---|---|
| HyTES (2,285) | **0.132** | 0.032 | 0.031 | 0.021 | 0.005 |
| P4 (300) | 0 | **0.131** | 0.013 | 0 | 0 |
| tuav city1 (475) | 0.002 | **0.037** | 0 | 0.002 | 0 |
| tuav village5/city7 (950) | 0.008 | 0.027 | 0.011 | 0.002 | **0.038** |

### Position error

(`why_pos.py`, `why_tilt.py`, `why_pnp.py`)

- **P4:**
  - The windows near the answer agree with each other to 3.8 m, but the answer is 15.6 m from truth (median), and the error grows with altitude (correlation 0.69).
  - The final error correlates **0.84** with altitude × tan(the generator's hidden boresight error).
  - Tilt from metadata is already corrected: the residual against pitch / roll has R² 0.003.
  - So **P4's position loss is the simulated camera-mount error, not matching precision.**
- **tuav city1:** the error (3.6 m) is about the same as the window agreement (2.6 m). Sub-cell refinement was already shown to give no pipeline gain.
- **Planar PnP (logged on every answer):** its heights are correct, but its attitude is off by about 3° on P4 and about 8° on tuav. Near nadir, tilt and translation trade off. PnP is worse than the ray position everywhere.
- **The real d1 camera** has a mount bias of about 0.6° / 0.9° (fixed correction about +0.038 on d1, leave-one-flight-out).
- **Decision (user, 16 Nov): boresight correction stays off.**

### High altitude and the matching gsd (W3)

(`why_gsd.py`)

The ×1.5 (coarser) scale finds a correct window where ×1.0 has none:

| altitude | coarser ×1.5 finds extra | no correct window at either scale |
|---|---|---|
| < 1000 m | 1.5 % | 6.8 % |
| 1000–2000 m | 0.0 % | 8.8 % |
| ≥ 2000 m | 0.0 % | 44.8 % |

- **Coarser matching is closed.**
- **Finer matching (×0.75)** is queued on the 615 HyTES frames above 1,000 m in the screening subset. It goes further only if it finds a correct window where ×1.0 has none on ≥ 3 % of frames **and** replay raises HyTES above 1,000 m on both folds with no new wrong answers.

---

## 14. Bugs found and fixed

| bug | effect | fix |
|---|---|---|
| all 64 `mt_` maps were one MeteorCrater template | every earlier `mt_` pipeline number invalid | maps rebuilt for dev sets (`_s0`) |
| HyTES truth off its map by 2–110 m per flight | understated HyTES scores, mis-scored answers | CFOG-measured correction (`_tc`) |
| `bench.sbatch` erased `NADIR_FIT_POS`; `sbatch --export` splits at commas | one "sim fit" run never applied it; one run had a job-wide override | export in the shell before sbatch |
| match-cache key had no canvas size | two-pass entries under canvas fit got the wrong cached result | canvas in the key |
| verify step: crop reads cancelled before verify, retry candidates verified against the primary-gsd crop and placed with the primary rectifier | worker crashes; first fix broke 7–10 placements (caught by `replay --validate`) | each candidate carries its own crop, query, rectifier and gsd; 13 / 13 parity |
| training OOM cascade at 640 × 704 | 141 / 250 steps silently skipped | cleanup outside `except`, `--accum`, stop at > 1 % skips; 39 older logs audited clean |
| impostor counting counted leaks | 1,469 "accepts" | false accept = more than 1,000 m off (297) |
| d1 lost frames at 12 workers under canvas fit | 461 / 479 of 500 | rerun at 8 workers |
| screen bar range ×0.9–1.1 | misjudged L1 | range ×0.8–2.0 |
| a third run started on a GPU already holding two (16 Nov 19:15) | the GPU reached 79.5 of 80 GB; coarse-stage out-of-memory crashed 6 worker shards of the fill-mask run (500 of its frames missing) | the added run was cancelled; the missing frames are queued for a rerun (`missing_keys.py`); rule: never more than two runs per 80 GB GPU |
| pooled RANSAC first tested at the single-window bar | false "+65 wrong" | re-tested on its own scale |

---

## 15. Where the remaining points are lost, and what is next

| loss | size per frame of its group | lever | status |
|---|---|---|---|
| HyTES never matched | 0.132 | finer matching gsd (W3); then high-altitude training data | W3 finer queued |
| P4 position (boresight) | 0.131 | camera-mount correction | off by decision |
| tuav village5/city7 wrong | 0.038 | abstention veto / rescue | dev + impostor runs running |
| HyTES / village5/city7 rejected | 0.031 / 0.011 | abstention corroboration rescue | same runs |
| city1 / HyTES position | 0.037 / 0.032 | none found (sub-cell no gain) | closed |
| more training of the same kind | ties | — | closed until new data exists |
| replacing the ResNet | below s250 | — | closed |

**Next, in order:**
1. Confirm what is close to shipping:
   - the impostor run of the current best (×1.05 false accepts, measured not computed)
   - abstention dev + impostor runs; abstention is adopted only if dev rises and false accepts don't
2. Read the W3 finer-gsd test, the fill-mask full-dev re-test, and the L2 and WiSE-FT screens (bars ×0.8–2.0).
3. **EfficientLoFTR and ALIKED as a fallback for high-altitude frames** (new lead, section 11): a logged run of each on the 308 frames s250 never places. Go further only if it places about 30 % of them with no more wrong accepts than s250.
4. High-altitude training data, only if W3 or step 3 shows a matcher can place those frames.
5. Final:
   - d1raw report
   - real Orin timing of canvas fit (the TensorRT plan is fixed at 640 × 480; canvas fit needs dynamic shapes)
   - the locked test sets, run once
