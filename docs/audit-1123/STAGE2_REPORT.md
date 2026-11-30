# Night of 15 Nov 2026: summary (details below)

**Status at 09:30.** The data, harness and matcher comparison stages are done. Training is past its first decision. Still running: N17 in the pipeline, a bar-scale check of the
best model, and a repeat of the control (measures pipeline run-to-run noise).

**What was found and fixed (each would have misled every later decision):**
1. Truth: the HyTES pipeline sets' truth is off their maps by 2-110 m per flight. Measured (CFOG), corrected where verifiable (`_tc`), confirmed independently against the 128k
   set (1-3 m). The bench sets were mildly affected, the `mt_` / `hif_` sets heavily.
2. **All 64 `mt_` maps matched the fine stage against MeteorCrater's map** (one copied template). Every `mt_` pipeline number so far is invalid. Fixed maps for 6 dev sets (`_s0`):
   CanyonLands / Ferrara / ImperialCA 0.53-0.63 -> 1.00.
3. Harness: the earlier "sim fit" pipeline run never applied the sim fit (`bench.sbatch` erased `NADIR_FIT_POS`); `sbatch --export` splits values at commas (one run
   ran with a job-wide RANSAC override; caught and re-run). Both are in memory now.

**What was measured (dev only; d1 / test untouched):**
- Matchers on 3,000 dev pairs: tuned brute force (s250_bf, L_bf) 8.1-8.2 pts/pair vs stock 4.6, RoMa 6.0, XoFTR 2.4-2.7, CFOG alone 1.9. No ensemble helps (RoMa rescues 1.4 % of
  pairs, at more accepted impostors and +640 ms).
- **Bar scale x1.30** (chosen on d1 before): confirmed on dev (x1.00 loses on HyTES and on real thermal).
- **Similarity fit**: +0.024 on HyTES renders, -0.035 on P4 (real camera). Not adopted.
- **Training with the new labels alone** (27k verified frames, 0.35 px): no gain over s250 (plateau ~ 90 % of pairs correct).
- **Training the CNN backbone** (batch-norm frozen) breaks the plateau on HyTES pairs (+0.4 to +0.9 pts/pair, reproduced over seeds). In the full pipeline, at matched bars (x1.30)
  vs s250bf x1.30, over 16 dev sets:

| recipe (cross-seed soup) | HyTES dev (2,285 frames) | real thermal: tuav_val + P4 (1,725) |
|---|---|---|
| layer2 + layer3 trained (3 seeds) | +0.010 +- 0.009 | **+0.016 +- 0.012** (tuav +0.019, P4 0) |
| layer2 + layer3, 70 % Thermal-UAV (2 seeds) | +0.012 +- 0.008 | +0.014 +- 0.011 |
| whole backbone, 70 % Thermal-UAV (2 seeds) | +0.016 +- 0.009 | +0.010 +- 0.011 |
| whole backbone, 40 % Thermal-UAV | +0.020 +- 0.010 | **-0.013 +- 0.013** |
  The gain is small (~1-2 points of 100 per frame) and consistent across seeds and variants. Each CI touches 0, but the variants agree. Whole-backbone training on HyTES needs
  more real thermal in the mix, or it trades real thermal away.
- Single trained models scatter by ~ +-0.02 in the pipeline: N17 (whole backbone, 85 % Thermal-UAV) real thermal -0.013 +- 0.015 vs N12 (70 %) +0.010 +- 0.010 -- more real thermal
  cannot plausibly hurt real thermal, so this is model-to-model noise. **Only seed-averaged soups are trustworthy pipeline evidence.**
- Watch item: YoloCA (repetitive fields): 2 of 120 frames turn from +10 into -20 in every backbone-trained model.

**Current best candidate:** the layer2 + layer3 soup (N6 + N8 + N14 s250, bars = s250_bf x 1.128 x 1.30). It is not proven better than s250bf x1.30 (CIs touch 0). Before any
choice: the bar check of this model, the control repeat (pipeline noise), the YoloCA frames, then test sets once.


### Final checks of the night (paired by frame vs s250bf x1.30; HyTES dev | real thermal)
- **The pipeline is deterministic**: a repeat of the control gives the same answers (0 % of frames differ, tuav_val 0.900 vs 0.901, difference -0.000 +- 0.001); a repeat of the 3-seed
  layer2+3 soup reproduces itself (+0.010 / +0.016 and +0.011 / +0.016). The +- in every comparison is therefore sampling over frames, not run noise.
- Bar scale of that soup: x1.15 +0.005 | +0.007; **x1.30 +0.010 | +0.016**; x1.50 +0.009 | +0.017 -> plateau from x1.30 (control only run at x1.30).
- 6-model soup (the 3 runs at 40 % + 3 at 70 % Thermal-UAV): +0.008 | +0.004 -> weaker than the 3-seed soup. Across all layer2+3 variants the real-thermal gain is +0.004 to +0.017
  (mean ~ +0.012): small, positive, not clearly different from 0.
- Correction: training does NOT lean on high frames as I wrote earlier. The sampler draws a 500 m band uniformly, so the 5 populated bands get 20 % of HyTES draws each: >= 2000 m
  gets 40 % of them (24 % of all draws at 40 % Thermal-UAV mixing, 12 % at 70 %), < 500 m gets 20 %. Thermal-UAV pairs are all 100-119 m: no real-thermal training at ~1,000 m.
- Shift of a flight against its map grows with height (Spearman 0.86): 5 m under 500 m, 8 m at 500-1,000, 13 m at 1,000-2,000, 60 m over 2,000 m (angle ~ 0.7-1.5 deg). Consistent with a
  ~1 deg pointing error (hypothesis; confounded with map type: the high flights mostly use Sentinel-2 maps). Within a flight, near-nadir and oblique frames carry the same shift
  (median difference 2.7 m of 31 m): the shift is not created by the synthetic obliqueness.

# Stage 2 (+ first Stage 3 finding): matchers measured on the NEW dev data (15 Nov 2026, night run)

## 0. What was added to Stage 0 tonight
- Every existing pipeline-format set mapped onto the new site split (`stage0_setmap.py` -> `stage0/pipeline_sets_split.csv`): 15 sets on dev sites (2,348 frames), 30 on test
  sites (4,847), 20 on train sites (no longer usable to evaluate a checkpoint trained on the new train split). `mt_*_old_*` sets identified by flight timestamp (each matched one site).
- Truth of the 39 dev / test sets measured with the same CFOG method and corrected with the same rule (>= 20 clear frames, >= 60 % within 5 px):
  **the `mt_` / `hif_` sets carry 25-110 m (1-2.8 sigma) of truth error against their own maps** (bench sets: 2-10 m). Checks:
  - the maps are not the cause: DeHoop map files registered against each other = 0.0 m (correlation 1.00);
  - it is per flight, constant in world coordinates (spread in world 11 m vs 40-70 m in the camera frame: not a pointing error);
  - **independent confirmation**: the same flights measured in the 128k set on the same Sentinel-2 map agree to 1-3 m (all 7 DeHoop flights incl. opposite signs, Langebaan,
    Theewaters23, Agulhas, LosAngeles). Bench sets differ from their 128k values as expected (different map: ref.tif, already HyTES-aligned).
  - kept raw (flagged): ControlledRelease x2, BrazoriaTX, HillerMountains, ImperialCA, KirunaSE, Agulhas mt_train_20231031 (inconsistent), 2 Tankwa/DeHoop h2750 sets (< 20 clear).

## 1. Pair-level comparison on the dev pair set (`hif_cmp.py`, `hif_cfog_pairs.py`, `stage2_report.py`)
3,000 pairs from 8 dev clusters: 1,500 true (every height band, half with run-time metadata error), 1,000 random impostors, 500 near-shift impostors.
Rules fixed before results: accept bar = 1 % of random impostors, fitted on the OTHER dev fold; contest bands (+10/+6/+3/0/-20); paired cluster bootstrap.

| matcher | fit | pts / true pair | correct (2 sigma) | wrong accepted | near-shift accepted | ms |
|---|---|---|---|---|---|---|
| stock MINIMA-LoFTR | homog | 4.64 | 0.496 | 0.010 | 0.022 | 29 |
| stock brute force (layer 8) | homog | 4.85 | 0.525 | 0.016 | 0.018 | 16 |
| s250 | homog | 6.87 | 0.731 | 0.009 | 0.030 | 28 |
| L | homog | 7.81 | 0.811 | 0.005 | 0.016 | 34 |
| **s250 brute force** | homog | **8.14** | 0.831 | 0.002 | 0.010 | 20 |
| **L brute force** | homog | **8.19** | 0.840 | 0.005 | 0.026 | 20 |
| s250 brute force | **sim** | **8.82** | 0.899 | 0.003 | 0.030 | |
| L brute force | **sim** | **8.64** | 0.893 | 0.010 | 0.036 | |
| MINIMA-XoFTR, map first | homog | 2.67 | 0.327 | 0.026 | 0.008 | 48 |
| MINIMA-XoFTR, query first | homog | 2.40 | 0.299 | 0.025 | 0.014 | 47 |
| CFOG (translation only) | peak | 1.93 | 0.250 | 0.025 | 0.038 | 302 (CPU) |
| MINIMA-RoMa | homog | 5.99 | 0.606 | 0.001 | 0.016 | 642 |
| MINIMA-RoMa | sim | 6.58 | 0.666 | 0.002 | 0.010 | |

Bootstrap (95 % CI): every fine-tuned model >> stock (+2.2 to +3.6 pts/pair); **L_bf vs s250_bf +0.05 [-0.22, +0.27]: no difference**; L (LoFTR output) vs s250_bf -0.32
[-0.67, +0.01]; XoFTR vs stock -1.95 [-2.93, -1.03].
Interpretation:
- Fine-tuning is the big lever (+3.5 pts/pair). Brute force beats the fine output for the tuned models (+0.4 for L, +1.3 for s250).
- s250_bf and L_bf are tied on dev pairs; L_bf accepts a little more near-shift impostors (0.026 vs 0.010, CI includes 0).
- **The 4-DOF similarity fit beats the homography by +0.5-0.7 pts/pair**, both by accepting more true pairs at the same impostor rate (0.854 -> 0.905 for s250_bf) and by
  placing them better (median 4.5 -> 3.9 m). -> Stage 3 candidate (below).
- XoFTR (re-tested as asked): worse than stock LoFTR everywhere except 100-300 m, collapses above 2,000 m. Not a candidate as a matcher.
- CFOG alone: no rotation / scale search, so it is not a matcher; its value stays as a model-free verifier / refiner (to test on pipeline near-misses).
- Weakest band for every model: 500-1000 m; then 2500-3000 m.
- Leakage check: L saw 99 ImperialCA frames (dev cluster C29) and 1,528 LosAngeles / TheewatersBox23 frames (now TEST): dev comparison unaffected (C29 lifts s250, which never saw
  it, equally); **L is contaminated on test** — any final test number for L must exclude those sites.

### Best of all? (complementarity, similarity fit, each at its own bar)
s250_bf alone: 90 % of true pairs correct. Pairs another matcher gets right that s250_bf misses: RoMa 21 (1.4 %), L_bf 26, XoFTR 2, stock 1, CFOG 1.
Cascade "s250_bf, else the other": RoMa +0.12 pts/pair but impostors accepted 0.018 -> 0.029 (each ~ -20 in the pipeline) and +640 ms; L_bf +0.05 with impostors 0.018 -> 0.034;
the rest +0.00. **No ensemble is worth it on dev: the gains must come from training and pipeline mechanics.** RoMa untuned (5.99) beats untuned LoFTR (4.64) but not the tuned ones.

## 2. Harness bugs found (and fixed)
1. `bench.sbatch` sets `NADIR_FIT_POS=${FIT_POS:-}`: passing NADIR_FIT_POS directly was erased. The earlier "s250bfsim" pipeline run never applied the sim fit (errors identical
   to the homography run frame by frame). Its "no effect" conclusion is void.
2. `sbatch --export=...,CONFIGS="...,..."` splits at commas: tonight's first dev pipeline job ran with a truncated config list and a job-wide NADIR_RANSAC_PX=8 (cancelled after 11
   min, resubmitted with exported env, checked in /proc/<pid>/environ). Earlier pipeline runs used `--export=ALL` with exported env: not affected.
3. The sim placement used a fixed 3 px RANSAC tolerance even for 8 px coarse-only matches: now follows NADIR_RANSAC_PX. New option `simacc`: inliers, H and inlier points
   (PnP) from the similarity. Default path unchanged (checked).

4. **All 64 `eval/maps/mt_*` maps were preprocessed from one template**: alt_range 557-1355 m and `fine_ref` -> MeteorCrater's reference map. On every mt_ set the fine
   stage matched against the WRONG place (pre/fine is a symlink to MeteorCrater), and sets outside 557-1355 m had no token levels (crash). Every mt_ pipeline number so far is
   invalid (tonight's dv_* runs on mt_ sets: discarded; bench, Swartberg, tuav, P4 maps are correct). The mt_ folders are shared with other jobs: untouched. Fix
   (`stage0_mapfix.py`): new map folders `s0_<map>` (same source tif, own fine working copy, alt range = the set's heights +- 10 %, as the team's own maps), set copies
   `<set>_s0`. Smoke test (10 frames / worker): CanyonLands-old, Ferrara, ImperialCA 0.53-0.63 -> 1.00; Kiruna 0.75; Agulhas-old (2,100 m) 0.18; one map lacked the 1,024 m
   bank with the exact height range -> margin added, rebuilt, smoke re-run; the dev pipeline runs wait for a smoke test without tracebacks.

### Valid pipeline numbers so far (dev sets on correct maps; paired bootstrap 95 % vs s250bf)
| config | Swartberg (2,600 m, 100) | tuav_val (real, 100-320 m, 1,425) | P4_val300 (real, ~1,000 m) |
|---|---|---|---|
| prod | 0.847 (-0.058 +- 0.051) | 0.880 (+0.012 +- 0.023) | 0.844 |
| s250bf (bars x1.00) | 0.905 | 0.869 | 0.850 |
| s250bf x1.30 / x1.50 / x1.75 | 0.912 / 0.906 / 0.905 | **0.901 / 0.901 / 0.900 (+0.032 +- 0.017)** | 0.850 |
| Lbf / Lbf x1.30 | 0.930 / 0.930 | 0.831 (-0.038 +- 0.020) / 0.865 | 0.844 / 0.846 |
| N1bf (bars x1.16 by T ratio) | 0.934 | 0.865 | 0.851 |
-> the bar scale x1.30 (picked on d1 before) is confirmed on a dev set (tuav_val, +0.032 +- 0.017), x1.50 / x1.75 add nothing; P4 and Swartberg do not separate configs.

### Stage 3: similarity fit in the full pipeline (pipeB, same-job homography control, paired by frame, `pipe_cmp.py`)
| config | HyTES dev pooled (2,285 frames) | tuav_val + P4_val300 pooled (1,725) | P4_val300 | tuav_val |
|---|---|---|---|---|
| s250bf (homography, control) | 0.787 | 0.862 | 0.850 | 0.869 |
| + sim placement (FIT_POS=sim) | **+0.024 +- 0.006** | -0.004 +- 0.004 | **-0.035 +- 0.016** | +0.003 |
| + sim accept (simacc, bars x0.82) | +0.028 +- 0.011 | -0.005 +- 0.013 | -0.032 | +0.001 |
| L bf + sim accept (bars x0.85) | +0.018 +- 0.014 | -0.028 +- 0.017 | -0.034 | -0.027 |
Switch applied (answer positions differ on 80-100 % of frames). HyTES gains at every tilt (MeteorCrater +0.04 / +0.09, Swartberg +0.04, Kiruna +0.05); P4 loses at every
tilt (-0.04 to -0.09), and P4 is not more oblique (median 6 deg vs 7-12 deg) -> a tilt gate is not justified. Likely mechanism: HyTES frames are rendered through an exact
pinhole model (a similarity is nearly exact), real cameras keep residual distortion that the homography absorbs. **Decision: sim placement NOT adopted** (the contest is real
UAV thermal; on real thermal it is neutral to harmful). **Caution for every pair-level result (dev pairs are HyTES renders): real-thermal pipeline sets decide.**

### Pipeline test of the backbone-trained models (same 16 dev sets, paired by frame)
vs s250bf at bars x1.00 (sv_s250bf, pipeB): N6s250 (bars x1.08 by T ratio) HyTES +0.013 +- 0.010, real thermal (tuav_val + P4) +0.025 +- 0.015; soup N6+N8 (x1.14) +0.014 /
+0.017. N6s250 at x1.30: HyTES +0.019 +- 0.009, real thermal +0.041 +- 0.016 (but higher bars alone lift s250bf on tuav).
**At matched bars (both x1.30; sets where s250bf x1.30 exists: Swartberg, tuav_val, P4)**: N6 real thermal +0.014 +- 0.011 (tuav +0.018 +- 0.013, P4 -0.002);
soup N6+N8 +0.009 +- 0.013. -> in the full pipeline the gain is small (<= ~0.015 on real thermal), far below the pair-level gain (early exit, fallbacks, coarse stage and
already-solved sets dilute it). s250bf x1.30 control on all 16 sets and the whole-backbone soups (N7, N7+N9) running.

### Matched-bar pipeline comparison (all 16 dev sets; reference s250bf x1.30; paired by frame; 95 % bootstrap)
| config | HyTES dev (2,285 frames) | real thermal: tuav_val + P4_val300 (1,725) |
|---|---|---|
| s250bf x1.00 | -0.010 +- 0.007 | **-0.026 +- 0.013** |
| N6s250 x1.30 (layer2 + layer3 trained) | +0.009 +- 0.008 | **+0.015 +- 0.011** (tuav +0.018 +- 0.013) |
| soup N6 + N8 x1.30 | +0.006 +- 0.009 | +0.010 +- 0.012 |
| soup N7 x1.30 (whole backbone) | **+0.020 +- 0.010** | -0.013 +- 0.012 |
(N7 + N9 soup at its T-ratio bars vs s250bf x1.00: HyTES +0.022, real thermal -0.016.)
Conclusions:
1. **Bar scale x1.30 confirmed on dev** (x1.00 loses on HyTES and on real thermal) -> the earlier d1-based choice now rests on dev data.
2. **Whole-backbone training on HyTES trades real thermal for HyTES**: more of the backbone trained = more HyTES gain and less real-thermal gain. Not adopted as is.
3. **layer2 + layer3 training: mildly positive on both** (+0.009 / +0.015) = most promising, NOT yet proven (CIs touch 0; the cross-seed soup is weaker).
4. Pair-level gains (+0.5-0.9 pts/pair on HyTES pairs) shrink to <= 0.02 in the pipeline and do not transfer to real thermal: **the HyTES dev pairs must not decide alone.**
5. Open test: N12 = whole backbone with 70 % Thermal-UAV pairs (vs 40 %): can more real thermal in training remove the trade-off?

### More seeds and more real thermal (dev pairs, homography, vs s250_bf)
- whole backbone: N7 s250 +0.68, N9 (seed 1) best +0.50, N11 (seed 2) s250 +0.67 -> reproducible on HyTES pairs; N10 (lr x0.3) s250 +0.87 (best pair score, 9.01).
- **N12 = whole backbone with 70 % Thermal-UAV pairs**: s250 +0.64 [+0.37, +0.90], = N7 (-0.04): more real thermal costs nothing on HyTES pairs.
- layer2 + layer3: N6 +0.53, N8 (seed 1) +0.15, N14 (seed 2) +0.52 -> mean ~ +0.40; **3-seed soup +0.39 [+0.21, +0.55]**; N13 (70 % Thermal-UAV) s250 +0.48.
- Pipeline tests queued / running at x1.30 vs the s250bf x1.30 control: N8 (does N6's real-thermal gain reproduce?), N12 (does more real thermal remove the whole-backbone
  trade-off?), N13 and the 3-seed layer2+3 soup.

### Real-thermal mixing decides the backbone trade-off (pipeline, x1.30 vs s250bf x1.30)
| model | HyTES dev | real thermal (tuav_val + P4) |
|---|---|---|
| whole backbone, 40 % Thermal-UAV (soup N7) | +0.020 +- 0.010 | -0.013 +- 0.013 |
| **whole backbone, 70 % Thermal-UAV (N12 s250)** | **+0.013 +- 0.008** | **+0.010 +- 0.010** (tuav +0.013 +- 0.011) |
| layer2+3, 40 % (N6 s250 / N8 s250, two seeds) | +0.009 / +0.008 | +0.015 / +0.010 |
-> more real thermal in training removes the whole-backbone trade-off (+0.023 on real thermal); N12 is the first whole-backbone model positive on both. Next: N16 (= N12 seed
1) for a cross-seed soup, N17 (85 % Thermal-UAV), N13 / layer2+3 soup pipeline results pending.

### layer2 + layer3 training is robust in the pipeline (x1.30 vs s250bf x1.30, all 16 dev sets)
| model | HyTES dev | real thermal | tuav_val | P4_val300 |
|---|---|---|---|---|
| N13 (70 % Thermal-UAV, 1 seed) | +0.012 +- 0.008 | +0.016 +- 0.011 | +0.020 +- 0.013 | -0.001 |
| soup N13 + N15 (70 %, 2 seeds) | +0.012 +- 0.008 | +0.014 +- 0.011 | +0.018 +- 0.013 | -0.005 |
| soup N6 + N8 + N14 (40 %, 3 seeds) | +0.010 +- 0.009 | +0.016 +- 0.012 | +0.019 +- 0.014 | +0.002 |
-> every layer2+3 variant gives ~ +0.012 HyTES / +0.015 real thermal (tuav ~ +0.019, P4 0); seeds and the 40 / 70 % mix do not change it. Watch item: YoloCA -0.04 in
every variant (n.s.; repetitive fields, where a wrong answer costs -20).

## 3. Stage 5: training on the new labels (27,257 verified frames, 0.35 px), checkpoints scored on the dev pairs
Recipe = L's (coarse transformer only, backbone frozen, 40 % Thermal-UAV pairs, batch 12, lr 1e-5), no mining; only the labels change.
| run | best ckpt | bf homog pts/pair | bf sim | vs s250_bf (bootstrap) | clean / perturbed |
|---|---|---|---|---|---|
| s250_bf (reference) | | 8.14 | 8.82 | | 8.22 / 8.06 |
| N1: stock init | s500 (s1000 equal) | 8.10 | 8.75 | -0.05 [-0.33, +0.15] | 8.30 / 7.89 |
| N2: s250 init | s500 / s1000 | 8.06 / 8.12 | 8.79 / 8.72 | -0.08 / -0.02 | 8.31 / 7.81 |
- **No gain: every tuned model sits on the same plateau (~90 % of true pairs correct, sim fit).** 4x more and 4x cleaner labels did not move it; a better start (s250) did not either.
- Both runs dip at s1500 (-0.35 to -0.46, CI excludes 0) and recover at s2000: checkpoint-to-checkpoint noise is ~0.3 pts/pair.
- The new-label models lose a little more under run-time metadata error than s250_bf (perturbed 7.8-7.9 vs 8.06).
- Thermal-UAV val (real thermal, dev) during N1: 0.89 correct at step 0 -> 0.98-0.99 from step 500: training on HyTES does not hurt real thermal.
- The remaining failures are rejections on hard terrain (MeteorCrater, Agulhas / Swartberg > 2,500 m) that CFOG registers model-free with the truth pose: the information is in
  the images. Next lever tried: **N3 = N1 + the backbone's last stage (layer3 + layer3_outconv, 2.3 M) trained at lr x 0.1, batch-norm frozen** (Stage 6).
- **N3 (Stage 6: backbone layer3 + layer3_outconv trained at lr 1e-6, batch-norm frozen; checked: only those tensors changed, max 3e-4; every batch-norm and other
  layer bit-identical to stock)**: N3s500_bf homog 8.31 / **sim 8.98 = best so far**; vs N1s500_bf (only the backbone differs) **+0.22 [+0.09, +0.35]** homog, +0.22 [+0.04, +0.44]
  sim; vs s250_bf +0.17 [-0.04, +0.37] homog, +0.16 [-0.02, +0.36] sim; vs L_bf sim +0.35 [+0.08, +0.64]; perturbed 8.15 (N1 7.89); 500-1000 m (MeteorCrater) 6.75 (N1 6.50);
  near-shift risk unchanged in the sim fit. Longer training hurts again (s1500 -0.13 to -0.18). -> **the frozen backbone was a real limit**; dose test N4 = layer3 at the full lr.
- **N4 (layer3 at the full lr; 6.5x more weight change than N3)**: s500 sim 9.00, s1000 homog 8.43; vs N1s500 +0.30 [+0.14, +0.47] (s500 homog), +0.35 [+0.07, +0.67] (s1000);
  vs s250_bf +0.14 to +0.29, CIs include 0. Same gain as N3 (saturates), holds longer over training.
- **N5 = N3 with seed 1 (reproducibility)**: s500 reproduces N3s500 (+0.04 / -0.06, CI incl. 0) and again beats N1 by +0.26 [+0.16, +0.35] -> the backbone gain is real.
  **But N5 s750 / s1000 collapse (-0.47 to -0.65 vs N3s500)**: at a constant lr the training is unstable after ~500 steps; the checkpoint choice is worth +-0.5 pts/pair, more than
  any change tested. -> next: weight averaging (soups of one run's checkpoints, and across the two seeds) and an lr schedule.
- **N6 (layer2 + layer3 trained, lr x 0.1)**: best checkpoint the EARLIEST, s250: homog 8.67, **sim 9.29 (94.1 % correct)**; vs N3s500 +0.36 [+0.19, +0.58] homog /
  +0.31 [+0.18, +0.45] sim; vs N1 +0.58 / +0.54; better than N1 at every checkpoint (+0.23 to +0.58). Near-shift accepted 0.034 (sim): watch in the pipeline.
  -> deeper backbone adaptation helps more and quickly. Next: N7 (whole backbone except batch-norm), N8 (= N6 seed 1), checkpoints every 125 steps.
- **Soups (weight averages)**: along one run they land mid-trajectory (no gain over the best checkpoint; they rescue a collapsed run: soupN5 sim 8.79 vs its late 8.34).
  **Across seeds at the same step (N3s500 + N5s500): vs s250_bf +0.23 [+0.01, +0.43] homog, +0.18 [+0.03, +0.33] sim = first significant win over s250_bf**, near-shift
  accepted 0.016 (lower). -> recipe: train two seeds, average them at the early best step (to do for N6 + N8).
- **N8 = N6 with seed 1**: best s500 homog 8.47 / sim 9.02, below N6s250 (8.67 / 9.29): seed noise ~0.3 pts/pair, and N6s250 is the best of many checkpoints (winner's curse)
  -> its +0.53 over s250_bf is optimistic. **Honest candidate: soup N6s250 + N8s250: vs s250_bf +0.37 [+0.19, +0.55] homog, +0.35 [+0.10, +0.58] sim**, perturbed 9.08
  (s250_bf 8.06); near-shift accepted 0.016 homog / 0.038 sim (to watch). In the pipeline test (pipeD4) with N6s250 (pipeD3), N3 / N1 (pipeD1), N4 (pipeD2).
- **N7 = whole backbone trained (conv1, layer1-3, all FPN output convs; every batch-norm frozen), lr x 0.1: best and most STABLE.** Every checkpoint s125-s750
  beats s250_bf: homog +0.34 to +0.68 (all CIs exclude 0), sim 9.11-9.34; s250 homog 8.82 / sim 9.34 (94.5 % correct); no collapse after 500 steps (s250-s750 all 8.7-8.8
  homog); near-shift accepted 0.010-0.028 (homog); perturbed 8.6-8.75 (s250_bf 8.06). The choice of checkpoint barely matters -> no winner's curse.
  Next: soup of N7 s250-s750 (no cherry-picking), N9 = N7 seed 1, then pipeline test.
- **N9 = N7 with seed 1**: best s500 homog 8.64, vs s250_bf +0.50 [+0.20, +0.90] -> the whole-backbone gain reproduces (a little lower than N7). Soup of N9's own
  checkpoints 8.42 (it accepts more random impostors, 0.033): averaging along one run is not always safe. **Cross-seed soup N7 + N9 (10 checkpoints): homog 8.70, vs s250_bf
  +0.57 [+0.17, +1.02]**; soup N7 alone 8.84, +0.69 [+0.27, +1.08]. Gains in every height band, most at 2,500-3,000 m (7.41 -> 8.4-8.8) and 500-1,000 m (6.35 -> 7.3-7.5).
  **Honest pair-level estimate of whole-backbone training: +0.5 to +0.7 pts/pair over s250_bf (HyTES pairs)**; pipeline tests (incl. real thermal) for soup N7 and N7+N9 queued.
- Deployment note for any backbone-trained checkpoint: the Orin's TensorRT part `minima_backbone` (nadirx/trt.py, off by default) is exported by tools/export_onnx.py from
  a checkpoint; it must be re-exported from the NEW checkpoint, or the board silently runs the stock backbone with the new transformer.
- Pipeline-level check of N1 / N2 (s500, bars x 1.16 by the same T-ratio rule) on the dev pipeline sets queued: the pair set no longer separates the tuned models.

## 4. Running / queued
- Dev pipeline baselines (7 configs) on the new dev pipeline sets.
- Stage 3: similarity fit in the pipeline (placement only; and accept too, bars x dev-pair T ratio 0.82 / 0.85), with a same-job homography control.
- Stage 5: training on the 27k verified labels: N1 from stock, N2 from s250 (L's recipe otherwise, no mining), checkpoints scored on the dev pairs afterwards.
