# Hybrid looks: rank 1 + its 4 looks when the sweep is sure, T9 otherwise

This pull request adds one optional coarse setting, `looks_top_z`, and a new arm `tools/param/arms/endterm_hybrid.json` built on
`endterm_best`. With the setting off (the default), nothing changes.

The hybrid arm changes how the shifted crops ("looks") are used:

| sweep z (`z_sweep`) | candidate list (Q1) | matched where |
|---|---|---|
| >= 6.1 (`looks_top_z`, the same bar as `last_answer_z`) | rank 1 + its 4 diagonal looks (160 m), 5 spots; ranks 2-30 dropped | all 5 in the main pass (top-5 bar); the one with the most inliers answers |
| < 6.1 | as endterm_best (Dtail): top 5, the 4 rank-1 looks, ranks 6+ | top 5 **and** the 4 rank-1 looks in the main pass (`topk` 9); fallback from rank 10 |

## Results first

Both sets ran on PARAM (A100, 60 s budget so no photo is cut by the 27 s deadline, 6 runs per GPU), full fine matching, paired
per photo against `endterm_best` in the same job. 500 photos per condition. Points: 10 / 6 / 3 / 0 per photo, -20 for a wrong answer.

**Change in total points against endterm_best** (better / worse photos in brackets):

| set, condition | endterm_best score | **hybrid** | T9 (looks in main pass everywhere) | three-band |
|---|---|---|---|---|
| dev2 exact | 0.8768 | **+48** (28 / 16) | +44 (25 / 14) | +36 (18 / 9) |
| dev2 real (heading 10 deg, scale 10 %) | 0.6698 | **+78** (38 / 17) | +64 (36 / 18) | +13 (29 / 20) |
| dev2 impostor (true place masked 1 km) | 0.1232 | +30 (4 / 1) | +30 (4 / 1) | - |
| d1 exact | 0.8446 | **+63** (17 / 4) | +55 (16 / 5) | +46 |
| d1 real | 0.7198 | +48 (18 / 8) | **+58** (18 / 7) | +38 |

**Wrong answers:** none added anywhere. dev2: exact 0 / 0, real 0 / 0, impostor 2 to 1 (hybrid and T9). d1: exact 0 / 0, real 4 / 4,
impostor 2 / 2.

**Hybrid against T9 directly** (same job): dev2 exact +4 (3 / 2), dev2 real +14 (3 / 0), dev2 impostor equal; d1 exact +8 (2 / 0),
d1 real -10 (0 / 1), d1 impostor equal. Summed over the four exact/real rows: hybrid +237, T9 +221.
The d1 real photo hybrid loses (452a0f5fd8a9) has z 6.16, just over the bar; T9 answered it from Q1 rank 5, which hybrid drops.

**Time** (median / p90 seconds per photo, exact metadata; 6 runs share each GPU, so absolute times are inflated, but every arm shares
the same way):

| set | endterm_best | hybrid | T9 |
|---|---|---|---|
| dev2 exact | 5.1 / 6.7 | 5.6 / 9.9 | 8.2 / 11.1 |
| dev2 real | 4.8 / 36.0 | 4.9 / 32.1 | 7.6 / 37.5 |
| d1 exact | 5.7 | 5.9 | 7.7 |

Hybrid answers almost as fast as endterm_best in the median and keeps most of T9's gain: on most photos (z >= 6.1) it matches 5
candidates, not 9. Photos past 27 s (would hit the real deadline): dev2 exact 19 / 19 / 20, real 67 / 61 / 66 (endterm_best / hybrid /
T9). On impostor photos (no true place to find) hybrid runs longer: past 27 s 314 vs 378 of 500, median 27.9 vs 29.7 s.

**Where the gain comes from (T9 vs endterm_best, dev2 exact, earlier Kaggle T4 run):** +76 points, of which +51 from photos with
z >= 6.1, +14 from 4-6.1 and +11 below 4. Above 6.1 a rank-1 look replaces rank 1's own answer with a better-centred one (median error
24 m to 14 m on the photos it fixes). Hybrid keeps that path there and skips ranks 2-5.

## Why the 6.1 bar

The bar reuses `last_answer_z` (6.1 in endterm_best), the level at which the pipeline already trusts Q1 rank 1 enough to send it as a
coarse answer. It was not fitted for this change. Where the true place sits in Q1, against z (endterm_best runs, truth within 128 m of a
Q1 spot):

| frames with z at or above | 4 | 5 | 6 |
|---|---|---|---|
| d1 exact: truth at rank 2-5 | 6 | 2 | 0 |
| dev2 exact: truth at rank 2-5 | 22 | 5 | 0 |
| d1 real (364 photos): truth at rank 2-5 | 11 | 4 | 1 (z 7.34) |

On exact metadata the truth was never off rank 1 above z 5.66. At real metadata one d1 photo (z 7.34, truth at rank 2, scored 10 by
endterm_best) would be lost by dropping ranks 2-5.

## Cost

- **z >= 6.1 (about 80 % of photos: d1 442 / 500, dev2 392 / 500):** 5 candidates, the same number as the endterm_best main pass, and
  no fallback (the list ends at 5). Usually less work than endterm_best when rank 1 fails, since ranks 6-30 are gone.
- **z < 6.1:** 9 candidates in the main pass instead of 5, like T9. T9 on the laptop (d1 exact) took median 4.4 to 5.8 s; on the
  Kaggle T4 (dev2 exact) median 7.3 to 13.2 s, p90 10.3 to 19.4 s. Hybrid pays this only below 6.1.
- **Not measured yet:** hybrid timing at the 27 s deadline with one process per GPU, and on the Orin. The PARAM numbers above use a
  60 s budget with 6 runs per GPU, so their times compare arms with each other, not with the deadline.

## Risks

- **Rank 1 wrong at high z:** with ranks 2-5 dropped above 6.1, a photo whose truth is at rank 2 is lost (one d1 photo at real metadata
  in 364).
- **More inliers is not always a better position:** in T9 on dev2, 26 photos moved 6 to 10 points and 12 moved 10 to 6, because a look
  with more inliers can sit worse. Hybrid has the same rule above 6.1.
- **Corroboration in final_rules** counts nearby candidates; looks 160 m from rank 1 could count as agreement. The impostor runs show
  no new false answers (2 / 2 on d1).
- **A new z gate:** one more confidence switch (`looks_top_z`), next to `rank1_fusion_below_z` and `last_answer_z`. All gates on z and
  looks are listed in the main repo's docs/log/Z_AND_LOOKS_RULES.md.

## What changes in the code

- `nadirx/config.py`: `looks_top_z=None` in DEFAULTS (off).
- `nadirx/coarse.py`: `add_looks(..., z=None, top_z=None)`; when `top_z` is set and `z_sweep >= top_z`, it returns rank 1 + its 4
  looks. The caller passes `z_sweep` and `cfg["looks_top_z"]`. Rank 1 never changes, so `last_answer_z`, the guess and
  `rank1_fusion_below_z` behave as before.
- `tests/check_rank1_looks.py`: the setting off, below the bar, at the bar, and with no z.
- `tools/param/arms/endterm_hybrid.json`: endterm_best + `looks_top_z` 6.1 + `fine_over` `topk` 9, `fallback_ranks` [10, 30].

Checks run: `tests/check_rank1_looks.py`, `check_corroborate.py`, `check_final_rules.py`, `check_switch.py` (all ok).

## Pending

- Timing at the real 27 s deadline with one process per GPU, and on the Orin.
- PARAM's d1 setup answers fewer photos than the laptop (endterm_best exact 0.8446 vs 0.9628 on the laptop), so its absolute d1 scores
  are low. The paired differences above are within one job and remain valid.

Jobs: d1 817548 (ideaforge_z3b60), dev2 817607 (ideaforge_z3d2; dev2 preprocess built in 817602 with stock tokens and the GLO-30 DEM).
