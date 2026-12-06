# Main benchmark

Current `main` is [`9cd7c2d`](https://github.com/atoms-matter/final-dance/commit/9cd7c2d). Its ≥ 1 km fine matcher is now `s0_1to3bb_C_seed0_s500` ("bb0").

**Results on PARAM:**
- **Normal frames:** 5,964 frames across 26 cases, run through the production serve path. No result was late, and there were 2 gross errors (beyond 8σ).
- **Displaced search:** the search centre is moved 5.5–7.5 km from the truth. Compared paired with the previous ≥ 1 km matcher (s250), bb0 adds 4 wrong answers and removes 1, on 660 frames.

**Not covered:** the Orin deadline and truth-masked negatives.

The previous version of this file benchmarked `06614a5`; section 6 compares the two.

## 1. Revision and execution

**Engine.** `9cd7c2d` = `06614a5` plus three commits:
- `9ba9e94`: no-sidecar low-altitude fallback restored, and unknown config keys rejected;
- `d6fa031`: answer budget 28.5 s;
- `9cd7c2d`: frames at 1,000 m and above routed to bb0 (sha256 `507a0b799eb1ade3`). Below 1 km is unchanged.

**Harness:**
- Production `run serve` entry point and release model routing.
- Each case's config is `the_chosen_one_final` with only store and image paths changed.
- The harness waited for `READY`, sent each frame once, checked each `RESULT` identifier, and scored with WGS84 geodesic error and the contest bands.
- Ground truth was removed from the serving payload.
- Search priors are fixed per frame: uniform within 5 km for normal frames; 5.5–7.5 km off for displaced search.
- Synthetic true-north yaw was converted to the magnetic convention the engine expects.
- Latency runs from sending a row to receiving its `RESULT`. A result after 30 s scores zero.

**Jobs:**

| Run | PARAM jobs | Hardware |
|---|---|---|
| 19 original cases | `818455`–`818460` | one node each on `rpgpu020`, `025`, `027`–`030`, 6–9 min per node |
| New cases and displaced search | `818532`, `818533` | `rpgpu029`, `rpgpu026`, about 20 min |
| Pose-layer test (section 7) | `818516` | `rpgpu030` |

All on 2 × A100 80 GB per node.

**Stores:**
- Prepared stores were reused for the 19 original cases.
- d1 and dev2: 100 % DEM coverage.
- P4 and Thermal-UAV: no DEM.
- HyTES: prepared GLO-30 DEMs.
- The 5 DEM-test HyTES sites used GLO-30 tiles.
- **FerraraIT and VintageDairy stores were built fresh** with this engine's `nadirx.preprocess` (VintageDairy 1.6 GB in 0.11 h).
  - FerraraIT uses its regime DEM.
  - **VintageDairy runs without a DEM:** there is no GLO-30 tile for it on PARAM, and the engine logs `DEM OFF`.

## 2. Scores on normal frames

### Dataset summary

| Case | Frames | Points | Score | Answered | Gross | Late | p50 (s) | p95 (s) | Max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d1 | 500 | 4804 | **0.9608** | 484 | 0 | 0 | 2.61 | 4.12 | 11.55 |
| dev2 | 500 | 4521 | **0.9042** | 488 | 0 | 0 | 2.52 | 5.90 | 19.29 |
| P4 | 300 | 2503 | 0.8343 | 288 | 0 | 0 | 2.88 | 8.92 | 16.27 |
| tuav_test | 2350 | 22407 | 0.9535 | 2274 | 1 | 0 | 2.45 | 3.41 | 9.55 |
| HyTES (15 cases) | 1018 | 7769 | 0.7632 | 947 | 1 | 0 | 4.03 | 7.64 | 25.72 |
| HyTES DEM-test sites (5) | 500 | 4192 | 0.8384 | 496 | 0 | 0 | 2.43 | 3.95 | 10.60 |
| FerraraIT (new, fresh store) | 60 | 557 | 0.9283 | 60 | 0 | 0 | 2.85 | 3.56 | 3.98 |
| VintageDairy (new, fresh store, no DEM) | 136 | 1260 | 0.9265 | 134 | 0 | 0 | 3.18 | 4.36 | 7.71 |

d1 and dev2 are report-only. dev2 was also part of the evidence for promoting bb0.

### HyTES per case

| Case | Frames | Points | Score | Answered | Gross | p50 (s) | p95 (s) | Max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cederberg | 145 | 1277 | 0.8807 | 145 | 0 | 4.43 | 6.17 | 7.82 |
| sthelena | 93 | 782 | 0.8409 | 93 | 0 | 3.82 | 4.64 | 4.92 |
| hif_SwartbergBox7ZA_tc_hi | 60 | 437 | 0.7283 | 60 | 0 | 6.33 | 8.09 | 9.03 |
| hif_WinelandsBox2ZA_tc_hi | 60 | 548 | 0.9133 | 60 | 0 | 5.62 | 8.25 | 8.97 |
| mt_test_20210804t125801_SuffolkGB_s0 | 60 | 226 | 0.3767 | 29 | 1 | 6.19 | 6.96 | 8.46 |
| mt_test_20231025t134650_TheewatersHytesCalZA_s0 | 60 | 472 | 0.7867 | 57 | 0 | 2.12 | 2.87 | 6.77 |
| mt_test_20231025t135824_TheewatersHytesCalZA_s0 | 60 | 495 | 0.8250 | 57 | 0 | 2.08 | 2.90 | 8.96 |
| mt_test_20231113t131047_TankwaKarooLVISBoxZA_s0 | 60 | 465 | 0.7750 | 60 | 0 | 2.42 | 3.42 | 4.71 |
| mt_test_NBakersfieldPipeline_20140707_67da_h750_s0 | 60 | 492 | 0.8200 | 58 | 0 | 1.85 | 3.04 | 3.80 |
| mt_test_TankwaKarooLVISBoxZA_20231113_7a50_h2250_s0 | 60 | 519 | 0.8650 | 60 | 0 | 3.69 | 6.20 | 6.83 |
| mt_test_TankwaKarooLVISBoxZA_20231113_89aa_h2750_s0 | 60 | 400 | 0.6667 | 60 | 0 | 4.93 | 5.81 | 8.83 |
| mt_test_old_20230621103516_s0 (Treviso) | 60 | 544 | 0.9067 | 60 | 0 | 2.53 | 3.22 | 3.57 |
| mt_val_20231026t124346_LangebaanBox9ZA_s0 | 60 | 379 | 0.6317 | 49 | 0 | 4.61 | 17.31 | 21.41 |
| mt_val_20231030t135315_DeHoopBox6ZA_s0 | 60 | 404 | 0.6733 | 55 | 0 | 4.52 | 12.59 | 22.30 |
| mt_val_DeHoopBox6ZA_20231030_25fe_h2750_s0 | 60 | 329 | 0.5483 | 44 | 0 | 5.41 | 20.29 | 25.72 |

### HyTES DEM-test sites (new in this benchmark)

| Case | Frames | Score | Answered | Gross | Height (m) | p50 (s) | p95 (s) | Max (s) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| hifdem_AlisoCanyonNHigh | 100 | 0.5120 | 96 | 0 | 132–873 | 2.61 | 7.26 | 9.05 |
| hifdem_GrandBlanco | 100 | 0.9450 | 100 | 0 | 276–711 | 2.77 | 3.91 | 7.12 |
| hifdem_LaPlata | 100 | 0.9360 | 100 | 0 | 467–574 | 1.84 | 2.84 | 3.65 |
| hifdem_NSanJacinto | 100 | 0.8650 | 100 | 0 | 41–745 | 2.50 | 4.73 | 10.60 |
| hifdem_TargetArea4 | 100 | 0.9340 | 100 | 0 | 322–558 | 2.38 | 3.08 | 3.94 |

These sets are built to stress terrain height: the metadata height is above take-off, not above the ground. All are below 1 km, so they use the unchanged low-altitude matcher.

### HyTES (15 cases) by height

| Band | Frames | Points | Score | Answered | Gross | p50 (s) | p95 (s) | Max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Below 1 km | 169 | 1125 | 0.6657 | 136 | 1 | 2.15 | 6.77 | 8.46 |
| 1–2 km | 208 | 1687 | 0.8111 | 202 | 0 | 2.38 | 4.73 | 8.96 |
| At least 2 km | 641 | 4957 | 0.7733 | 609 | 0 | 4.56 | 8.23 | 25.72 |

### Thermal-UAV by flight

| Flight | Frames | Points | Score | Answered | Gross | p50 (s) | p95 (s) | Max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DJI_202512171221_003 | 367 | 3666 | 0.9989 | 367 | 0 | 2.49 | 3.38 | 3.87 |
| DJI_202512171302_004 | 429 | 4232 | 0.9865 | 424 | 0 | 2.49 | 3.07 | 7.69 |
| DJI_202512171702_005 | 59 | 470 | 0.7966 | 49 | 0 | 2.73 | 7.26 | 7.67 |
| DJI_202512171806_006 | 161 | 1606 | 0.9975 | 161 | 0 | 2.47 | 3.07 | 3.55 |
| DJI_202512211108_015 | 433 | 3973 | 0.9176 | 407 | 0 | 2.43 | 6.86 | 7.62 |
| DJI_202512212147_018 | 461 | 4325 | 0.9382 | 444 | 1 | 2.46 | 3.53 | 9.55 |
| DJI_202512212224_019 | 308 | 2975 | 0.9659 | 304 | 0 | 2.35 | 3.10 | 7.56 |
| DJI_202512212251_020 | 132 | 1160 | 0.8788 | 118 | 0 | 2.20 | 6.71 | 7.37 |

### Score bands

| Dataset | +10 | +6 | +3 | 0 (match) | 0 (no match) | −20 |
|---|---:|---:|---:|---:|---:|---:|
| d1 | 475 | 9 | 0 | 0 | 16 | 0 |
| dev2 | 402 | 81 | 5 | 0 | 12 | 0 |
| P4 | 202 | 75 | 11 | 0 | 12 | 0 |
| tuav_test | 2204 | 60 | 9 | 0 | 76 | 1 |
| HyTES (15 cases) | 565 | 332 | 49 | 0 | 71 | 1 |

### Gross errors (normal frames)

| Case | Frame | Error |
|---|---|---:|
| Thermal-UAV | `DJI_202512212147_018_test_changsha_city1_300_ortho_night_DJI_20251221221428_0383_T.png` | 1,516.2 m |
| HyTES Suffolk | `20210804t125801_SuffolkGB_h499_r0_149.png` | 4,686.3 m |

Both frames were gross errors under `06614a5` too. The Thermal-UAV gross error at 676 m under `06614a5` (`..._0396_T.png`) is gone.

## 2b. Retrieval (coarse stage) on normal frames

Measured from the same runs: each frame's serve log records the coarse stage's ranked spots. A spot counts as a hit when it lies within half of the frame's ground footprint (the shorter side) of the true position.

- **R@k:** a hit among the first k spots of the coarse ranking. Only the top 20 are logged, so R@20 is the deepest.
- **Fine-stage candidates:** a hit among the spots actually handed to the fine stage. That is up to 30 spots, including the four shifted looks around rank 1; when rank 1 is confident (sweep z ≥ 6.1), it is rank 1 and its looks only.

| Case | Frames | R@1 | R@5 | R@10 | R@20 | Truth among fine-stage candidates | Median rank-1 error (m) | Median half footprint (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| d1 | 500 | 0.956 | 0.960 | 0.962 | 0.966 | 0.986 | 7 | 98 |
| dev2 | 500 | 0.864 | 0.896 | 0.908 | 0.930 | 0.982 | 23 | 427 |
| P4 | 300 | 0.987 | 0.993 | 0.993 | 0.993 | 1.000 | 31 | 821 |
| tuav_test | 2350 | 0.955 | 0.969 | 0.975 | 0.980 | 0.991 | 4 | 77 |
| cederberg | 145 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 78 | 1627 |
| hif_SwartbergBox7ZA_tc_hi | 60 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 91 | 1742 |
| hif_WinelandsBox2ZA_tc_hi | 60 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 81 | 1742 |
| mt_test_20210804t125801_SuffolkGB_s0 | 60 | 0.617 | 0.683 | 0.683 | 0.683 | 0.817 | 22 | 225 |
| mt_test_20231025t134650_TheewatersHytesCalZA_s0 | 60 | 0.950 | 1.000 | 1.000 | 1.000 | 1.000 | 34 | 690 |
| mt_test_20231025t135824_TheewatersHytesCalZA_s0 | 60 | 0.967 | 0.983 | 0.983 | 1.000 | 1.000 | 47 | 717 |
| mt_test_20231113t131047_TankwaKarooLVISBoxZA_s0 | 60 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 47 | 1067 |
| mt_test_NBakersfieldPipeline_20140707_67da_h750_s0 | 60 | 0.983 | 0.983 | 0.983 | 0.983 | 1.000 | 23 | 491 |
| mt_test_TankwaKarooLVISBoxZA_20231113_7a50_h2250_s0 | 60 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 78 | 1478 |
| mt_test_TankwaKarooLVISBoxZA_20231113_89aa_h2750_s0 | 60 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 98 | 1806 |
| mt_test_old_20230621103516_s0 (Treviso) | 60 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 31 | 674 |
| mt_val_20231026t124346_LangebaanBox9ZA_s0 | 60 | 0.850 | 0.917 | 0.933 | 0.967 | 1.000 | 82 | 1637 |
| mt_val_20231030t135315_DeHoopBox6ZA_s0 | 60 | 0.883 | 0.967 | 0.983 | 0.983 | 1.000 | 82 | 1582 |
| mt_val_DeHoopBox6ZA_20231030_25fe_h2750_s0 | 60 | 0.867 | 0.950 | 1.000 | 1.000 | 1.000 | 104 | 1791 |
| sthelena | 93 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 67 | 1605 |
| FerraraIT | 60 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 29 | 684 |
| VintageDairy | 136 | 0.853 | 0.890 | 0.912 | 0.941 | 1.000 | 12 | 268 |
| hifdem_AlisoCanyonNHigh | 100 | 0.810 | 0.880 | 0.890 | 0.920 | 0.930 | 39 | 365 |
| hifdem_GrandBlanco | 100 | 0.950 | 0.970 | 0.970 | 0.980 | 1.000 | 17 | 317 |
| hifdem_LaPlata | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 14 | 342 |
| hifdem_NSanJacinto | 100 | 0.860 | 0.890 | 0.900 | 0.920 | 0.940 | 18 | 272 |
| hifdem_TargetArea4 | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 13 | 282 |
| **HyTES (15 cases), pooled** | 1018 | 0.948 | 0.970 | 0.974 | 0.977 | 0.989 | | |
| **HyTES DEM-test sites, pooled** | 500 | 0.924 | 0.948 | 0.952 | 0.964 | 0.974 | | |

**Reading:**
- The coarse stage rarely misses outright.
- The weakest cases are Suffolk (R@1 0.617, 0.817 among the fine-stage candidates), Aliso Canyon (0.810), North San Jacinto (0.860), VintageDairy (0.853) and dev2 (0.864).
- The half-footprint criterion is wide at altitude (about 1.6–1.8 km above 2 km), so R@1 is near 1 there. The median rank-1 error shows how close rank 1 actually lands.

## 3. Displaced search: wrong answers when the search centre is 5.5–7.5 km off

**Setup:**
- 40 frames per HyTES case, plus 100 P4 frames, chosen by a fixed hash.
- The search centre is placed 5.5–7.5 km from the truth.
- Many answers are still correct ("leaks"), because the coarse search reaches beyond 5 km at altitude.
- **What counts is wrong answers, beyond 8σ.**

**Arms:**
- every case runs on `main`;
- cases with frames at 1 km or above also run on a control that is `main` without `s250_high`, i.e. s250 at ≥ 1 km, as before `9cd7c2d`.

**Paired totals, 660 frames on the 15 cases with ≥ 1 km frames:** wrong answers **3 → 6**, with **4 new and 1 removed**. Answered 294 → 341.

| Case (frames ≥ 1 km in the 40) | main: answered / wrong | s250 control: answered / wrong |
|---|---|---|
| FerraraIT (35) | 8 / 1 | 9 / 1 |
| P4, 100 frames (53) | 43 / 3 | 46 / 2 |
| cederberg (40) | 27 / **1** | 23 / 0 |
| hif_SwartbergBox7ZA_tc_hi (40) | 23 / **1** | 21 / 0 |
| hif_WinelandsBox2ZA_tc_hi (40) | 37 / 0 | 38 / 0 |
| Theewaters 134650 (29) | 11 / 0 | 11 / 0 |
| Theewaters 135824 (27) | 5 / 0 | 6 / 0 |
| Tankwa 131047 (40) | 6 / 0 | 5 / 0 |
| Tankwa 7a50 (40) | 23 / 0 | 18 / 0 |
| Tankwa 89aa (40) | 31 / 0 | 21 / 0 |
| Treviso (27) | 30 / 0 | 31 / 0 |
| Langebaan (40) | 14 / 0 | 13 / 0 |
| De Hoop 135315 (40) | 16 / 0 | 16 / 0 |
| De Hoop 25fe (40) | 4 / 0 | 3 / 0 |
| sthelena (40) | 35 / 0 | 33 / 0 |

**Wrong answers that differ between the arms (all ≥ 1 km):**

| Frame | Height | main | s250 control |
|---|---:|---|---|
| FerraraIT `r1_145` | 1,093 m | 5,361 m off (−20) | no answer |
| FerraraIT `r3_048` | 1,025 m | no answer | 1,447 m off (−20) |
| P4 `test_0071` | 2,337 m | 6,952 m off (−20) | 36 m (+10) |
| Cederberg `r0_035` | 2,461 m | 4,489 m off (−20) | no answer |
| Swartberg `r1_283` | 2,955 m | 370 m off (−20, just past 8σ ≈ 352 m) | 99 m (+3) |

P4 `test_0190` (1,238 m) is wrong in both arms, about 11.2 km off.

**Below 1 km** (main only, same matcher as before):
- wrong answers on TargetArea4 `r1_039`, Suffolk `r0_052`, North Bakersfield `r0_286` and P4 `test_0148` (164 m, wrong in both arms);
- 0 wrong on VintageDairy and the other four DEM-test sites.

**Reading.** The promotion commit reported 0 new wrong answers for bb0 in this mode on 10 HyTES sites. This wider set finds 4 new and 1 removed, on Cederberg, Swartberg, P4 and FerraraIT. Truth-masked negatives, where the true place is removed from the candidates, are not run here: the cleaned engine no longer has that test hook.

## 4. What bb0 changed (paired, from the promotion commit)

| Test | s250 at ≥ 1 km → bb0 | Gross |
|---|---|---|
| dev2 (500) | 0.8818 → 0.9042 (+112 points) | 0 |
| dev2 below 1 km (309) | identical frame by frame | 0 |
| dev2 ≥ 1 km (191) | 0.7848 → 0.8435 (38 better / 11 worse) | 0 |
| 10 held-out HyTES sites ≥ 1 km (718) | 0.7191 → 0.7423 (+167 points) | 0 |

## 5. Pose-layer test on `9cd7c2d` (job 818516, same harness, one part switched off per arm)

| Part | Set | Gain from the part [95 % CI] | Better / worse | Gross without → with |
|---|---|---|---|---|
| DEM | HyTES 15 cases (1,011) | **+0.084** [+0.055, +0.118] | 249 / 71 | 0 → 1 |
| Image-tilt blend | P4 (300) | **+0.071** [+0.037, +0.104] | 85 / 31 | 0 → 0 |
| Image-tilt blend | HyTES 15 cases (1,018) | +0.007 [−0.027, +0.037] | 158 / 138 | 1 → 1 |
| Image-tilt blend | Thermal-UAV (560 of 588) | 0.000 | 0 / 0 | 1 → 1 |

**Per HyTES case:**
- 12 of 15 gain from the blend.
- **Cederberg (−0.094) and St Helena (−0.159) lose.** These are the two sites left out of the pooled tilt-weight fit.
- Without them, the gain is +0.046 on 780 frames.

**Thermal-UAV:** the blend moved 274 of 560 positions, but none across a scoring band.

## 6. Comparison with the previous benchmark (`06614a5`)

Same harness, keys and priors. Latency differences mix GPU load with the code changes.

| Case | `06614a5` | `9cd7c2d` | Points | Better / worse |
|---|---:|---:|---:|---|
| d1 | 0.9608 | 0.9608 | 0 | 0 / 0 |
| dev2 | 0.8818 | 0.9042 | +112 | 38 / 11 |
| P4 | 0.8437 | 0.8343 | −28 | 10 / 17 |
| tuav_test | 0.9463 | 0.9535 | +168 | 121 / 62 |
| HyTES (15 cases) | 0.7434 | 0.7632 | +201 | 12 of 15 cases up |

- **Thermal-UAV:** its change does not come from bb0, because its frames are about 300 m. It comes from `9ba9e94`, `d6fa031` or GPU load, and was not isolated.
- **P4:** 150 of its 300 frames are ≥ 1 km, so its −28 includes bb0.

## 7. Not covered

- **Orin:** the Orin numbers in the README are for `06613fd` (26 s budget, d1 below 150 m). `9cd7c2d` loads a second LoFTR and has a 28.5 s budget, and has not been run on the board.
- **Truth-masked negatives** (section 3).
- **Fresh preprocessing** for the 19 original cases, d1 and dev2. Only FerraraIT and VintageDairy were built fresh.
