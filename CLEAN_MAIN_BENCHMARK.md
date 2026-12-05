# Cleaned main benchmark

The cleaned main engine preserved every frame's score on d1 and dev2. The full single-pass sweep completed 4,668 frames across 19 cases, with zero late results and three gross errors.

## Revision and execution

- Tested engine [`06614a5`](https://github.com/atoms-matter/final-dance/commit/06614a5e9cef7cb55ebc6402fe53fc1d99105a1c). The subsequent [`a9fbeb4`](https://github.com/atoms-matter/final-dance/commit/a9fbeb4) changed only the repository README.
- The test used the production `run serve` entry point and the release model routing. The harness waited for `READY`, sent each selected frame once, verified its `RESULT` identifier, and checked every finished shard against the frozen case manifest.
- PARAM jobs `818287` and `818288` completed with exit code 0 on `rpgpu025` and `rpgpu026` in 21m 20s and 20m 52s. Four GPUs ran up to four serving processes each. Sampled mean utilization per GPU was 65.2%, 64.3%, 63.9%, and 63.4%, including loading and the final shards.
- Prepared feature stores were reused. d1 used the corrected GLO-30 DEM, with 100% coverage of the map and its 20 km buffer. dev2 also logged 100% map coverage. P4 and Thermal-UAV used their existing stores without DEM. HyTES used the prepared DEM stores.
- The harness removed ground truth from the serving payload and generated fixed search priors within 5 km for benchmarking. Synthetic true-north yaw was converted to the magnetic convention expected by the cleaned engine. Scores use WGS84 geodesic error and the contest scoring bands. Latency is measured from sending each row to receiving its `RESULT`. A result after 30 s scores zero.
- These are unmasked development and transfer cases. The sweep measures PARAM serving and does not cover fresh preprocessing, masked negatives, or the Orin deadline.

## Scores

### Dataset summary

| Case | Frames | Points | Score | Answered | Gross | Late | p50 (s) | p95 (s) | Max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d1 | 500 | 4804 | 0.9608 | 484 | 0 | 0 | 2.37 | 3.55 | 11.61 |
| dev2 | 500 | 4409 | 0.8818 | 484 | 0 | 0 | 2.46 | 5.91 | 19.05 |
| P4 | 300 | 2531 | 0.8437 | 287 | 0 | 0 | 2.33 | 4.93 | 7.49 |
| tuav_test | 2350 | 22239 | 0.9463 | 2313 | 2 | 0 | 3.62 | 5.44 | 19.53 |
| HyTES (all 15 cases) | 1018 | 7568 | 0.7434 | 938 | 1 | 0 | 4.24 | 8.52 | 25.45 |

### HyTES per case

| Case | Frames | Points | Score | Answered | Gross | Late | p50 (s) | p95 (s) | Max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cederberg | 145 | 1261 | 0.8697 | 145 | 0 | 0 | 4.74 | 6.18 | 8.35 |
| sthelena | 93 | 794 | 0.8538 | 93 | 0 | 0 | 4.13 | 4.93 | 5.19 |
| hif_SwartbergBox7ZA_tc_hi | 60 | 427 | 0.7117 | 60 | 0 | 0 | 6.75 | 8.52 | 9.13 |
| hif_WinelandsBox2ZA_tc_hi | 60 | 537 | 0.8950 | 60 | 0 | 0 | 5.64 | 8.22 | 8.76 |
| mt_test_20210804t125801_SuffolkGB_s0 | 60 | 226 | 0.3767 | 29 | 1 | 0 | 6.45 | 7.44 | 7.83 |
| mt_test_20231025t135824_TheewatersHytesCalZA_s0 | 60 | 499 | 0.8317 | 55 | 0 | 0 | 2.16 | 8.77 | 9.54 |
| mt_test_NBakersfieldPipeline_20140707_67da_h750_s0 | 60 | 492 | 0.8200 | 58 | 0 | 0 | 1.86 | 3.01 | 3.67 |
| mt_test_TankwaKarooLVISBoxZA_20231113_89aa_h2750_s0 | 60 | 386 | 0.6433 | 60 | 0 | 0 | 5.25 | 6.15 | 9.26 |
| mt_val_20231026t124346_LangebaanBox9ZA_s0 | 60 | 358 | 0.5967 | 50 | 0 | 0 | 4.85 | 22.75 | 25.04 |
| mt_val_DeHoopBox6ZA_20231030_25fe_h2750_s0 | 60 | 288 | 0.4800 | 40 | 0 | 0 | 6.47 | 23.05 | 25.45 |
| mt_test_20231025t134650_TheewatersHytesCalZA_s0 | 60 | 450 | 0.7500 | 58 | 0 | 0 | 2.14 | 3.41 | 7.77 |
| mt_test_20231113t131047_TankwaKarooLVISBoxZA_s0 | 60 | 458 | 0.7633 | 59 | 0 | 0 | 2.78 | 4.75 | 8.82 |
| mt_test_TankwaKarooLVISBoxZA_20231113_7a50_h2250_s0 | 60 | 493 | 0.8217 | 60 | 0 | 0 | 3.89 | 6.87 | 7.61 |
| mt_test_old_20230621103516_s0 | 60 | 528 | 0.8800 | 60 | 0 | 0 | 2.55 | 3.27 | 3.30 |
| mt_val_20231030t135315_DeHoopBox6ZA_s0 | 60 | 371 | 0.6183 | 51 | 0 | 0 | 4.47 | 19.73 | 22.28 |

### HyTES by altitude

| Case | Frames | Points | Score | Answered | Gross | Late | p50 (s) | p95 (s) | Max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Below 1 km | 163 | 1077 | 0.6607 | 130 | 1 | 0 | 2.19 | 7.27 | 7.83 |
| 1–2 km | 214 | 1694 | 0.7916 | 206 | 0 | 0 | 2.51 | 5.23 | 9.54 |
| At least 2 km | 641 | 4797 | 0.7484 | 602 | 0 | 0 | 4.81 | 16.10 | 25.45 |

### Thermal-UAV by flight

| Case | Frames | Points | Score | Answered | Gross | Late | p50 (s) | p95 (s) | Max (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DJI_202512171221_003 | 367 | 3614 | 0.9847 | 367 | 0 | 0 | 3.60 | 4.27 | 6.12 |
| DJI_202512171302_004 | 429 | 4204 | 0.9800 | 426 | 0 | 0 | 3.69 | 4.68 | 19.53 |
| DJI_202512171702_005 | 59 | 478 | 0.8102 | 49 | 0 | 0 | 4.34 | 15.38 | 15.97 |
| DJI_202512171806_006 | 161 | 1592 | 0.9888 | 160 | 0 | 0 | 3.75 | 4.54 | 6.00 |
| DJI_202512211108_015 | 433 | 3961 | 0.9148 | 424 | 1 | 0 | 3.62 | 5.80 | 17.31 |
| DJI_202512212147_018 | 461 | 4268 | 0.9258 | 455 | 1 | 0 | 3.58 | 5.74 | 17.91 |
| DJI_202512212224_019 | 308 | 2910 | 0.9448 | 304 | 0 | 0 | 3.48 | 5.20 | 15.39 |
| DJI_202512212251_020 | 132 | 1212 | 0.9182 | 128 | 0 | 0 | 3.32 | 5.57 | 13.77 |

### Score-band counts

| Dataset | +10 | +6 | +3 | 0 (match) | 0 (no match) | −20 |
|---|---:|---:|---:|---:|---:|---:|
| d1 | 475 | 9 | 0 | 0 | 16 | 0 |
| dev2 | 380 | 99 | 5 | 0 | 16 | 0 |
| P4 | 209 | 69 | 9 | 0 | 13 | 0 |
| tuav_test | 2140 | 125 | 43 | 3 | 37 | 2 |
| HyTES | 532 | 354 | 48 | 3 | 80 | 1 |

## Previous main comparison

The d1 and dev2 comparisons use the previous main serving run on the same keys with the same simulated search priors. d1 DEM coverage improved from 61.9% to 100% between runs. GPU concurrency also changed, so latency differences do not isolate the cleanup.

| Dataset | Prior score | Clean score | Per-frame point changes | Status changes | Prior p50 / p95 (s) | Clean p50 / p95 (s) |
|---|---:|---:|---:|---:|---:|---:|
| d1 | 0.9608 | 0.9608 | 0 | 0 | 2.58 / 3.54 | 2.37 / 3.55 |
| dev2 | 0.8818 | 0.8818 | 0 | 0 | 2.17 / 5.80 | 2.46 / 5.91 |

Earlier transfer runs used an in-process runner, different simulated priors, and a 27 s runner budget. Their scores can give context, but changes across the two protocols cannot be attributed to the cleanup.

| Case | Earlier main score | Clean main score |
|---|---:|---:|
| P4 | 0.8367 | 0.8437 |
| Thermal-UAV | 0.9442 | 0.9463 |
| Cederberg | 0.8697 | 0.8697 |
| St Helena Bay | 0.8538 | 0.8538 |
| Swartberg | 0.6017 | 0.7117 |
| Winelands | 0.5617 | 0.8950 |

## Gross errors

| Case | Frame | Error | Emitted by | Earlier transfer run |
|---|---|---:|---|---|
| Thermal-UAV | `DJI_202512211108_015_test_changsha_city1_300_ortho_day_DJI_20251221113555_0396_T.png` | 676.3 m | Fine match | Gross error |
| Thermal-UAV | `DJI_202512212147_018_test_changsha_city1_300_ortho_night_DJI_20251221221428_0383_T.png` | 1,516.2 m | Coarse last answer | Gross error |
| HyTES Suffolk | `20210804t125801_SuffolkGB_h499_r0_149.png` | 4,686.3 m | Fine match | Abstained under the earlier protocol |

The longest p95 tails were on De Hoop (23.05 s and 19.73 s across its two cases) and Langebaan (22.75 s). All results still arrived within 30 s on PARAM.
