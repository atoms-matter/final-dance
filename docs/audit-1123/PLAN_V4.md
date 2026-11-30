# Plan v4: both threads, one plan (21 Nov 2026)

Covers the fine-matcher work (this repo) and the final-evaluation audit (`~/Desktop/Ideaforge/final-audit-2026-11-19/`, HANDOFF.md).
Written before any new experiment. Nothing below runs until the user says go, except work already in flight (marked IN FLIGHT).

---

## 1. Phase 1: state of play

### 1.1 What is running or finished but unrecorded
| item | state | action taken |
|---|---|---|
| pair6 / pair7 (809957 / 809958, PARAM) | IN FLIGHT since 14:48: true-bf reruns for the three-way (272 / 264 / 116 frames left), polarity screen (488 left), training b_adfrz, b_adfw1, swap_resnet_s1, lr5e5_noad_s1, then pair scoring | none needed; monitor on |
| audit d1 check (809955, PARAM) | lap_best done: **d1 0.8164, 429 / 500 answered, 0 wrong**. lap_final13_g3 crashed after 16 s: one-off DEM read error (`TIFFReadEncodedTile() failed` on the GLO-30 tile written at 14:46, right after the storage recovery); the tile reads cleanly now | **resubmitted only the final arm, unchanged (809966)**; record in audit REPORT R3b + STATUS when done. No d1 delta yet |
| 11 pair-level results unreadable during the storage fault | finished, never scored | **scored today** (STAGE1_REPORT 21 Nov 15:30): adapter soup best, 8.96 (+0.82 vs s250) |
| storage fault (OST0012) | fixed; all 354 hung files read | recorded; pair jobs restarted |
| other `ideaforge_*` jobs on the shared account | `speed_v2` FAILED, `speed_v2_emu` waiting on it, `gw_*` FAILED, `ms_r1ms` running, `rank_judge` finished; owner unknown (teammates / other sessions) | **not touched**, not part of this plan |
| laptop | no systemd queues, GPU idle, audit worktree clean at 6144300. A name-level scan finds ~20 run folders not named in RESULTS_LOG / REPORT; they are fold parts (bs*_w*), determinism checks and the Modal runs cut by the spend limit (scale30, invert), all summarised under other names | nothing outstanding found; no spot-check of each folder |
| `s250bb` = `stockbb` on every metric | checked: the files differ only in `ms_per_pair`. "bb" scores the ResNet backbone alone, and s250 was trained with the backbone frozen, so the two backbones are identical | expected, not a load failure |

### 1.2 Conclusions resting on weak or wrong evidence
| claim | problem | resolution |
|---|---|---|
| "current best 0.8553" (CURRENT_BEST.md) and **the audit's final arm** | both use `match_canvas: fit` without `NADIR_FIT_DIRECT`: the mixed matcher path (F1). On Thermal-UAV 85 % of calls go to MINIMA's wrapper (resize to 640, fine stage on). dev2's share is unmeasured | three-way (IN FLIGHT) decides the path; a 20-frame trace on dev2 measures how much of the audit arm it affects (E0b) |
| adapter pipeline screen +0.018 ± 0.012 | measured on the mixed path; driven by tuav v5c7 = areas s250 trained on | redo on the chosen path, judged on clean sets (E2) |
| tuav_val "clean" (STAGE0_REPORT) | contradicted by PLAN_V3 A1: 950 of 1,425 frames are village5 / city7, areas in s250's training. Absolute tuav numbers are inflated; paired s250-family comparisons stay fair | report city1 separately in every decision (already the rule; keep it) |
| pair-level wins (adapter, softmax, soup) | pair-level has predicted the pipeline badly before (real-thermal rho -0.21) | none adopted until a pipeline screen (E2) |
| dev loss table (STAGE1 1.3) | predates the shard-bug fix in `stage1_loss.py` and the true-bf path | regenerate on the chosen path (CPU, E0c) |
| abstention "kept" | +0.0004, timing confound (shadow logging on the clock) | stays optional; no further spend unless free |
| step B "RoMa finds X % of never-matched" | RoMa never ran (161 Tracebacks) | E7 |
| audit transfer estimate 45-60 % | depends on dev2's mount offset; d1 check is the independent test | IN FLIGHT |
| audit night proxy | -0.0208 vs own normal (rule -0.02 missed by 0.0008); proxy = polarity flip only | real night data needed (E5) |

### 1.3 Out-of-date configs and ship paths
- Audit serve config `overnight/final_config_v2.json` is the lap_final5 era: must become lap_final13_g3 + the matcher decision before shipping.
- Two "current bests": CURRENT_BEST.md (cluster, 4,010-frame mixed dev, 0.8553) and lap_final13_g3 (laptop, dev2 500 real, 0.8444). They measure different things (matcher on proxy sets vs the whole pose chain on the final camera). **Proposal:** the reference becomes **lap_final13_g3 + whatever matcher wins**, scored on both dev2 (laptop, live) and the 4,010 dev (cluster), with d1 report-only.
- Nothing is in the product repo (F3), the audit branch is not pushed, TensorRT plan fixed at 640 x 480 (F2), **no Orin timing for either thread**, storage at 100 km over the 512 GB SSD (audit estimate). These are shipping risks, not accuracy questions; they need a board and a ship decision from you.

### 1.4 How the threads relate
| | fine-matcher thread | audit thread |
|---|---|---|
| what it improves | the matcher (does a window match, how many inliers) | everything after the match: height (DEM), heading, tilt, fallbacks |
| measured on | 4,010 dev frames: HyTES renders, P4 synthetic, Thermal-UAV (cluster) | dev2 500 real frames, final camera (laptop) |
| baseline | s250 bf fit (0.8553) | the same engine config (0.7782 on dev2) -> 0.8444 |
| where its loss sits | HyTES high altitude never matched (0.118 of 0.22) | position precision (2-sigma answers 0.118 of 0.156) |

- **They stack in principle** (different stages), but not automatically: the audit's image-tilt fusion uses the matcher's correspondences, so a matcher change moves the pose too. Every matcher candidate must be re-run inside lap_final13_g3 on dev2.
- **They point to the same next lever.** On dev2 the matcher already finds the place (matcher precision loss ~ 0; retrieval 1.00 below 1 km). The points are in pointing: the audit's oracle shows a per-frame tilt of 0.2 deg would give dev2 ~ 0.988, and the refined tilt is at 0.54 deg. The tilt is measured from the matcher's correspondences. So **the matcher's next job is sub-pixel geometry for the pose**, not more place recognition (except above 1 km and at night).

### 1.5 Honest summary
- **Known:** canvas fit + bars x1.05 beat s250 bf at a crop (dev, paired); the audit chain is +0.061 on dev2 with 0 wrong; on dev2 the loss is precision, not matching; the adapter is the strongest pair-level gain (+0.73-0.82) and is largest at the highest altitude band; LoRA, WiSE-FT, longer training on the same data and DINOv2 backbones do not help.
- **Believed, not shown:** that pair-level adapter / softmax gains reach the pipeline; that the audit gain transfers (45-60 %); that the matcher is robust at night (proxy only) and at 2-3 km (synthetic only); that everything fits the Orin's 30 s and memory.
- **Open:** which matcher path (three-way, in flight); real night; real hills; real 2-3 km; Orin time.

---

## 2. Phase 2: HyTES verdict

**What it is.** 128,457 frames (204 flight segments, 80 sites), rendered from NASA HyTES airborne LWIR through the **d1 camera model** (320 x 256, fx 200.27, d1 distortion), with HyTES's own per-pixel geolocation (renderer exact to 1e-6 px). Reference maps are **NAIP (1-2 m, US) or Sentinel-2 (10 m)**. Stage 0 (15 Nov) measured and corrected the truth: per-segment shift HyTES-to-map median 34 m (p90 84 m), pure shift (rotation 0.23 deg, scale 0.6 %); per-frame CFOG labels verified to median 0.35 px (split-half 0.36 px, vs RoMa 0.99 px, 0 > 8 px). Usable verified pool ~40 k frames (train 27,257 / dev 7,446 / test 5,296), split by 66 site clusters >= 18.6 km apart (fixes the team's two leaks).

Provenance of each row: **[today]** = re-measured on 21 Nov; **[15 Nov]** = from the Stage 0 report, not re-run.

**Pool size, reconciled [today]:** the table has 128,457 rows; `label_status` verified 39,999 / line 35,359 / outlier 1,460 / none 51,639. The `usable` column (64,407) also counts line-labelled frames, which Stage 0 excluded (10.7 % > 8 px). Training uses **verified only: 27,257 train / 7,446 dev / 5,296 test**. (Today's day / night, map-source and terrain shares below were computed on the 64,407; the verified subset is a part of it and has the same 0 % night.)

| check | result |
|---|---|
| leakage into dev sets [today] | the `mt_train_*` pipeline dev sets are all **dev**-split sites. Closest call: `mt_train_old_20230622114838` is **FerraraIT (dev)**; four other lines from the same day are **RovigoIT (train), 22 km away**, outside the 15 km cluster rule (Stage 0 minimum between splits: 18.6 km). Same landscape type (Po valley farmland), different ground: not a leak, but not an independent region either. s250 never saw HyTES; L-family checkpoints trained on bench sites (known) |
| labels [15 Nov] | 0.35 px median vs CFOG end-to-end, 0.99 px vs RoMa, 0 > 8 px; not re-run today |
| day / night [today] | **0 % night**: local solar hour 8.8-16.0 in every split |
| reference side vs Cartosat-3 PAN 0.28 m [today] | **none is PAN**. NAIP (RGB -> grey, 1-2 m) for 2/3, Sentinel-2 10 m for 1/3 (usable only at >= 6.7 m/px). Matching runs at 1-8 m/px, so PAN's resolution matters little; its band (0.5-0.85 um vs NAIP visible) and the no-GCP map shift do |
| altitude [today] | match gsd 1.0 m/px (100-300 m) to 8 m/px (> 2.5 km); 100-300 m: 1,089 verified train frames only; 1,500-2,000 m only in test |
| terrain [today] | every class in every split; relief low in most frames (median relief flag 0) |
| sensor character [today] (200 frames each; medians; column / row fixed-pattern noise as a fraction of image SD, corner-minus-centre brightness in SDs, Laplacian / SD) | **dev2 real (final camera):** FPN 0.038 / 0.022, vignette -1.75, fine detail 0.39, ~1,000 grey levels. **HyTES training renders:** 0.059 / 0.050, -1.23, 0.58, ~1,200 levels. d1: 0.060 / 0.055, -0.35, 0.35. tuav_val: 8-bit source (256 levels). HyTES pipeline set Agulhas: no vignette (+0.50), smooth (0.24). -> **the training renders already carry vignetting and fixed-pattern noise of dev2's order**; dev2's vignette is stronger and its fine detail lower. A modest augmentation fit closes it; not a blocker |
| season gap [today] | flight-to-map median 42 days; realistic |
| visual sample, CFOG re-run on fresh pairs | **not done today** (the 15 Nov label sheet and pair check stand) |

**Verdict.** Good enough for what it has been used for: **daytime cross-modal place matching and geometry labels at 1-8 m/px**. The labels are accurate (0.35 px), so it also supports **sub-pixel geometry training** (idea A). It is **not** a source for: night (none), the final camera's sensor artefacts (unchecked), real hilly relief (little), PAN's look (no PAN), or 1.5-2 km training data. Its synthetic high-altitude difficulty is partly a map artefact: real dev2 above 1.5 km answers 86 % of frames, HyTES above 2 km never matches 36 %.

**Fixes I can do without you:** (a) a small sensor-augmentation fit (stronger vignette, less fine detail, AGC 8-bit) to dev2's statistics above; (b) re-register the 35k line-labelled frames (Stage 0 open item 4) to add high-altitude data; (c) day-to-night proxies (polarity, contrast compression, thermal crossover) as augmentation only, never as evidence.

**Needs your decision:** real night data (section 4, E5) and whether any PAN imagery beyond dev2's maps is available to us.

---

## 3. Phase 3: where the points go

### 3.1 dev2, final arm lap_final13_g3 (500 real frames, 0.8444, total loss 0.156) [REAL]
| class | lost (accuracy) | share |
|---|---|---|
| answered within 2 sigma, not 1 sigma | **0.118** | 76 % |
| no match | 0.022 | 14 % (all above 1 km) |
| within 4 sigma | 0.014 | 9 % |
| within 8 sigma | 0.002 | 1 % |
| wrong (> 8 sigma) | 0 | 0 |

| altitude | n | accuracy | loss (share of total accuracy) |
|---|---|---|---|
| < 350 m | 129 | 0.816 | 0.047 (2 sigma 0.043) |
| 350-1,000 m | 180 | 0.916 | 0.030 |
| 1-1.5 km | 104 | 0.836 | 0.034 (no match 0.010) |
| > 1.5 km | 87 | 0.749 | 0.044 (no match 0.012, 4 sigma 0.008) |

**Decomposition of the final arm's own errors [today, from its 489 answers; in-sample oracles = upper bounds]:**
| component | how measured | worth if removed |
|---|---|---|
| map shift (world-frame constant) | mean error E +6.6 / N +0.7 m below 350 m, E +4.8 / N +1.5 m at 350-1,000 m (consistent with the audit's tile shift) | **+0.019** |
| residual mount (body-frame constant growing with height) | 0.34 deg / 0.40 deg left after the fusion | **+0.038**, but only reachable by same-airframe calibration (organiser question) |
| per-frame scatter (both constants removed) | SD 5 / 7 m below 1 km, 13-16 m at 1-1.5 km, 21-23 m above 1.5 km | halving it: total +0.127 with both constants, so **~+0.07 from scatter**. Above 1 km the scatter is mostly attitude (~0.6-0.65 deg); below 350 m it is not tilt (200 m x 0.5 deg = 1.7 m), it is map / match / truth noise |
| no match above 1 km | 11 frames | +0.022 at most |

Reading: the 6 m shift is under 1 sigma at < 350 m (sigma ~8.6 m), so it does not by itself push answers out; it combines with ~5 m of scatter (median error 7.6 m vs sigma 8.6 m). **What a better per-frame tilt can win is the attitude part of the scatter above ~1 km: realistically a part of ~0.07.** The audit's own estimate for a learned sub-pixel stage is +0.01-0.02 over the refined tilt, and its LoFTR fine re-match kept only 127 of 617 inliers at 3 px.

Older causes (audit ledger on the earlier best, inherited, not re-measured): matcher precision, retrieval, timing and wrong answers ~0 on dev2; the 16 unanswered frames had the truth in the top 5 for 11, with 40-138 inliers vs a bar of 145.

### 3.2 4,010-frame dev (cluster, current best 0.8553; loss table on 15 sets, mixed path, pre-fix) [PROXY]
Never matched 0.118 (HyTES > 2 km: 0.36 per frame), position 0.045 (P4 0.14), rejected 0.028, coarse miss 0.019, wrong 0.009, decision 0. To be regenerated on the chosen path (E0c).

### 3.3 What the final test stresses that dev2 / d1 do not
| risk | evidence today | size if it bites |
|---|---|---|
| **Orin time / memory** (30 s, 3 failures = all remaining no_match) | none measured; laptop median 2.8 s, max 26.8 s; Nano estimate 17 s median for a lighter chain | catastrophic tail; the largest unmeasured risk |
| **2-3 km** | dev2 tops at 2,017 m; synthetic 3 km runs; HyTES > 2 km never-matched 36 % | the band most likely to lose points |
| **night** | proxy only (-0.02 / -0.0125) | unknown; HyTES has no night |
| **hills** | DEM height adopted; parallax on warped real frames -0.016; map shift on hilly maps unknown (hillshade idea) | moderate |
| **new airframe / mount** | d1 check in flight; mount calibration +0.074 only on the same airframe | 0.03-0.08 |
| **storage at 100 km** | estimate 160 GB products + 443 GB raw vs 512 GB | blocks preprocessing |

---

## 4. Phase 4: ideas per gap, ranked
Score = expected final-test value / cost, with risk of new wrong answers as a veto.

### Gap P: pointing and position precision (0.118 on dev2; the largest)
**Ranking caveat:** about half of the image-tilt fusion's dev2 gain is dev2's constant mount offset (shuffle test), and on an aligned camera the shipped fusion is roughly neutral (+0.0004). The d1 check (resubmitted, 809966) is the transfer test; d1 is low-altitude only (100-350 m), where tilt matters least. **A1's priority is conditional on d1:** if lap_final13_g3 gains on d1, A1 stays in the first wave; if d1 is flat or negative, A1 drops below H1-H2.

| # | idea | why | expected gain | cost | Orin / 30 s | risk | cheap test -> kill |
|---|---|---|---|---|---|---|---|
| **A1** | **Domain-trained sub-pixel fine stage** for the pose: put back a fine stage (the pipeline runs coarse-only), trained on HyTES / P4 for thermal-to-map regression (XoFTR-style fine regression or LoFTR's fine level re-trained), used only on the accepted answer's inliers | tilt error is limited by the correspondences (robust solvers did not help; refinement + filter took 0.66 -> 0.54 deg); HyTES labels are 0.35 px | **+0.01-0.02 on dev2** (audit estimate); the attitude part of the ~0.07 scatter above 1 km is the ceiling. Not computed from an oracle curve | 1-2 days, 1 GPU-day | one extra small forward on one crop per answered frame (< 0.2 s) | low: changes pose, not accept | offline on the 482 dev2 answers: tilt error on frames >= 350 m. **Proceed if <= 0.48 deg on both axes; otherwise kill** |
| A2 | Line / edge features (roads, field edges) for tilt | edges survive thermal-to-PAN; sub-pixel along the normal | unknown | days | CPU | low | same offline tilt test |
| A3 | Map shift from GLO-30 hillshade co-registration (preprocessing) | GLO-30 is geolocated independently of the no-GCP ortho | ~0.03 on hilly maps, 0 on flat | 1 day | preprocessing only | low (abstains on flat) | needs a hilly PAN map: none; build the abstain check on dev2 |

### Gap H: no match and weak matches above 1 km (dev2 0.022 + HyTES 0.118 + the 2-3 km risk)
| # | idea | why | expected gain | cost | Orin | risk | cheap test -> kill |
|---|---|---|---|---|---|---|---|
| **H1** | **ResNet adapter (soup) in the pipeline** | +0.82 pts/pair, largest in the top band (6.35 -> 7.56) | the high-altitude no-match share; maybe +0.005-0.015 dev2, more on HyTES | already trained; screens only | ~0 ms extra (3x3 conv) | near-shift accepts +0.02 at pair level: watch impostors | pipeline screen on the chosen path + dev2 inside lap_final13_g3. **Kill if no gain above 1 km or any new wrong / more false accepts** |
| H2 | **MatchAnything-ELoFTR** (per its paper and model card, unverified by us: Apache-2.0; pretrained on synthetic cross-modal pairs incl. visible-thermal and day-night) as init or as a teacher. Check the licence file and that the checkpoint loads (keys, a smoke match) before scoring | the only large-scale cross-modality pretraining that matches our architecture family; our stock ELoFTR scored 6.10, MatchAnything's version is built for this gap | unknown; could replace s250 as init | pair-level scoring 1 GPU-hour; fine-tune from it 1 GPU-day | ELoFTR is LoFTR-family, TRT-friendly | low at pair level | pair-level vs s250bf. **Kill if < s250bf + 0.10 overall and < +0.5 in the top band** |
| H3 | Exact softmax attention (b_attn) | +0.10 over its control, stable, half the near-shift accepts | small | trained; screens only | SDPA on Orin: needs timing | low | same screen as H1, only if H1's screen is set up anyway; combine H1+H3 only if both pass |
| H4 | High-altitude data: re-register the 35k line-labelled frames + RoMa step B (never ran) | the never-matched class is a data problem (training never saw these scenes) | unknown | 1 day CPU/GPU | none | none (data) | share of never-matched frames RoMa / CFOG can place; **kill if < 10 %** |
| H5 | Altitude-band bars (2-D calibration) | correct windows at 0.54 of the bar at altitude | small | replay CPU | none | false accepts: rule on impostors | replay on folds |

### Gap N: night (unmeasured on real data)
| # | idea | why | cost | test -> kill |
|---|---|---|---|---|
| **N1** | **Real night evaluation first: Boson-nighttime** (per search snippets, unverified: gated on Hugging Face, night thermal UAV vs Bing satellite, ~33 km^2 mostly desert, paired crops 10k / 13k / 27k train / val / test; satellite side under Bing Maps terms) | the only real night thermal-to-satellite data found; tells us whether night is a problem before spending on it. Its own day reference does not exist, so the comparison is our matcher on Boson night vs on our day sets at the same gsd | download + pair-level eval, < 1 day | **if night pts/pair < 0.8 x our day level at matched gsd: night training becomes priority 1; if >= 0.95 x: close night** |
| N2 | Night training: Boson pairs + MatchAnything's synthetic day-night pairs + crossover augmentation | only if N1 shows a gap | 1-2 GPU-days | pair-level then pipeline |

### Gap D: domain specialisation (feeds H and P)
| # | idea | why | verdict |
|---|---|---|---|
| D1 | Sensor-faithful augmentation fitted to dev2 frames (fixed-pattern noise, vignetting, AGC, blur) | HyTES renders lack the final camera's artefacts | cheap; fold into every new training |
| D2 | Map-time adaptation during preprocessing: synthesise thermal-like views of the test region's PAN map and adapt the adapter (self-supervised, 24-48 h, any hardware) | the region is unseen but its map is given in advance | later: needs H1 first; risk of overfitting a region |
| D3 | Distillation from a big teacher (MatchAnything-RoMa) on unlabelled real thermal (Thermal-UAV, Boson) | pseudo-labels where we have no truth | later, after H2 |
| D4 | DINOv3 (allowed; satellite variant exists) features | DINOv2 failed badly as a backbone (0.2-7.2 pts); retrieval is not the bottleneck | **not now** |
| D5 | Removing the fine transformer | already removed (coarse-only); the opposite (A1) is the useful direction | closed |

### Gap O: Orin, deployment (not accuracy, but can zero the score)
| # | item | needs |
|---|---|---|
| O1 | Time the final arm on the board, worst-case frames, with the page cache dropped | **a board** |
| O2 | TRT dynamic shapes (or a 640 x 480-only config) | the three-way result decides |
| O3 | Storage at 100 km: prune products, separate map mount | decision |
| O4 | Update the serve config to lap_final13_g3 + matcher; port to the product repo | your OK to merge / push |

### Closed (do not revisit without new evidence)
LoRA, WiSE-FT, checkpoint soup of the control, longer training on the same data, DINOv2 backbones, W1 / W3, fill mask, CLAHE, pooled RANSAC, re-centre, sub-cell, S2 map shift, heading-fixed PnP, pose-plausibility verifier, altitude schedule on top of the filter, footprint-mean DEM.

---

## 5. Order of experiments and decision rules (fixed now, before results)

Common rules: dev2 live runs on the laptop, one GPU job at a time, as systemd user units; cluster jobs via pair3.sbatch with the OST health check first; no d1 tuning; 0 new wrong answers everywhere; every adoption also passes an impostor run (false accepts <= baseline).

| step | what | where | rule |
|---|---|---|---|
| **E0a** IN FLIGHT | three-way: true bf at fit vs mixed vs bf crop, fold-tuned bars | PARAM pair6/7, then CPU | higher fold-tuned primary wins; tie -> true bf (deployable path). Report city1 / P4 / HyTES separately |
| E0b | 20-frame path trace of lap_final13_g3 on dev2 (`NADIR_PATH_TRACE`) | laptop, 5 min | measurement only: share of wrapper calls; if > 20 %, the audit arm is re-run on the E0a winner path before anything else |
| E0c | regenerate the dev loss table on the winner path with the fixed scorer | CPU | measurement only |
| E1 | **re-baseline**: lap_final13_g3 on the winner path: dev2 500 (laptop) + 4,010 dev (cluster) + impostor | both | becomes the single reference (CURRENT_BEST.md rewritten). **Prerequisites:** (1) the cluster audit copy has GLO-30 for d1 only (one tile, N19 E073): fetch the tiles for every dev site (US, South Africa, Italy, Sweden, China) or run the 4,010 dev with `dem_height` / `image_tilt_dem` off and say so; (2) HyTES / P4 metadata carry rendered (exact) attitude, so the tilt fusion has little to do there: the 4,010 dev mainly checks that the audit arm does not hurt matching |
| E2 | H1 adapter soup (and H3 softmax) pipeline screen on the 1,600 subset, then full dev; then inside lap_final13_g3 on dev2 | PARAM 2 nodes, then laptop | **dev (stage-5 rule, as 16 Nov):** bars chosen on dev-A, scored on dev-B and swapped; adopt for the next step if the primary is >= +0.005 over the control and no group (city1, P4, HyTES) is below -0.005; then the full dev with a paired bootstrap CI above 0. **dev2:** >= +0.005, >= 4 of 5 folds, 0 new wrong, false accepts <= baseline. **Prerequisites:** the swap loader and the coarse-attention switch exist only in `repo_bench` on the cluster: port both to the audit engine (`match_minima.load_matcher`) with a test that the s250 path is bit-identical when off |
| E3 | H2 MatchAnything-ELoFTR pair-level | PARAM 1 GPU, 1 h | kill if < s250bf + 0.10 and top band < +0.5; else fine-tune from it (same recipe as the adapter) and enter E2 |
| E4 | A1 sub-pixel fine stage (priority set by the d1 result): train on HyTES / P4 exact labels, offline tilt test on the 482 dev2 answers | PARAM 1-2 GPUs train; laptop offline test | proceed live if the tilt error (frames >= 350 m) is <= 0.48 deg on both axes (now 0.54 / 0.54); otherwise kill. Live rule as E2 (dev2) |
| E5 | N1 Boson-nighttime pair-level eval (needs your OK) | PARAM 1 GPU | night < 0.8 x day level -> N2 next; >= 0.95 x -> close night; between -> night augmentation only |
| E6 | H4 RoMa step B + re-registration of the 35k line frames | PARAM | kill if < 10 % of never-matched frames become placeable |
| E7 | H5 altitude-band bars | CPU replay | adopt only with impostors <= baseline on both folds |
| later | D2 map-time adaptation, D3 distillation, A2 lines, A3 hillshade, O1-O4 | | after E2-E5 |

GPU use: PARAM runs E0a now (2 nodes); E2 and E3 can share 2-3 nodes as soon as E0a ends; E4 training on 1 node in parallel. The laptop does dev2 live runs (E0b, E1, E2-dev2, E4 live) strictly one at a time.

## Sources (web, 21 Nov; facts above taken from search results, not from the papers themselves)
- [MatchAnything (arXiv 2501.07556)](https://arxiv.org/abs/2501.07556), [model card](https://huggingface.co/zju-community/matchanything_eloftr)
- [Boson-nighttime dataset](https://huggingface.co/datasets/xjh19972/boson-nighttime), [STHN (arXiv 2405.20470)](https://arxiv.org/html/2405.20470v3), [Long-range UAV thermal geo-localization (arXiv 2306.02994)](https://arxiv.org/pdf/2306.02994), [UASTHN (arXiv 2502.01035)](https://arxiv.org/pdf/2502.01035)
- Recent thermal-to-satellite work: [SCC-Loc (arXiv 2604.03120)](https://arxiv.org/abs/2604.03120), [ScalLoc (arXiv 2610.14866)](https://arxiv.org/pdf/2610.14866), [Structure-aware matching (arXiv 2610.12835)](https://arxiv.org/pdf/2610.12835)
- The audit's own literature list (REPORT section Q): OrthoLoC, XoFTR, PCWLAD, UAV-TIRVis.

## 6. Decisions needed from you
1. **Night data:** may we register for and download Boson-nighttime (Hugging Face, gated: shares contact details; satellite side under Bing Maps terms) for evaluation and, if needed, training?
2. **MatchAnything weights** (Apache-2.0): OK to use as an init / teacher?
3. **Orin board:** is one available for timing, and when?
4. **Reference:** OK to make "lap_final13_g3 + winning matcher path" the single current best (replacing CURRENT_BEST.md's definition)?
5. **Ship:** OK to push the audit branch and start porting to the product repo, or wait until E2?
