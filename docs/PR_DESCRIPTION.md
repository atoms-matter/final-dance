# Coarse stage: fused rank 1 when token search is unsure, and diagonal fallback looks

This pull request adds two options to the coarse stage of the final-dance engine (`current_best/engine/nadirx/coarse.py`) and turns
both on in the end-term best arm (`endterm_best.json`). In the code both default to off, so any other arm gives exactly
the same answers as before.

1. **Fusion-first rank 1** (`rank1_fusion_below_z`): when token search is unsure (its confidence `z_sweep` is below 4), the fused
   list's best spot goes to slot 1 and token search's best spot moves to slot 2.
2. **Diagonal fallback looks, "Dtail"** (`looks: "tail"` with diagonal `looks_dirs`): the top 5 hold five real candidates. Four copies
   of rank 1, shifted 160 m along the diagonals, are tried only when none of the top 5 gives an accepted match.

The main arm now carries these settings (add the same lines to any other arm to turn them on there):

```json
"rank1_fusion_below_z": 4.0,
"looks": "tail",
"looks_dirs": [[1, 1], [-1, -1], [-1, 1], [1, -1]]
```

## Results first

- **The main arm as merged, points (dev2, Kaggle T4, 500 photos, options off vs on, same photos and error draw):**
  - dev2 exact: 0.8568 to 0.8582 (+7 points; 14 better / 16 worse).
  - dev2 real: 0.5726 to 0.5748 (+11 points; 22 better / 17 worse).
  - 0 wrong answers in all four runs. Median time unchanged or lower (exact 7.3 to 6.7 s, real 7.0 s both).
  - Fusion-first rescues 4 photos from 0 points (all 1,870-2,020 m, z 2.4-3.7). Most other changes are correct matches moving
    between 10 and 6 points, many at z >= 4 where fusion-first does not act, so they come from the Dtail layout or timing noise.
- **Recall:** fusion-first raises R@1 a lot and keeps R@5. dev2 pooled over exact, real and terrain metadata: R@1 0.659 to 0.699
  (+76 / -16 photos), R@5 0.765 to 0.768 (+6 / -2).
- **Points, test arms (BoQ/MegaLoc on):** here the R@1 gain gives no points. Fine matching already tries every top-5 spot, so moving the right spot into slot 1
  rarely changes the answer.
  - dev2 exact: 0.8794 to 0.8782 (4 better / 5 worse).
  - dev2 real: 0.6414 to 0.6406 (0 better / 1 worse).
  - d1 exact: 0.9500 to 0.9520 (1 better / 0 worse).
- **Dtail on top of fusion-first** raises R@5 further, and all of that comes from terrain-type error. dev2 pooled R@5 0.765 to 0.774
  (+22 / -9); terrain alone 0.482 to 0.508 (+18 / -5); exact and real swap single photos.
  - On the older d1 logs: R@5 0.878 to 0.895 (+79 / -2) over 9 conditions.
  - d1 exact points: 0.9520, the same as fusion-first alone (4 better / 7 worse).
  - dev2 points for Dtail: see the main-arm runs above (both options together).
- **Why Dtail and not D2.** The same options also give "D2" (`looks: "top"` with diagonal `looks_dirs`: two diagonal looks inside
  the top 5). D2 scores a few photos higher on d1 exact points (0.9572, 5 better / 3 worse against fusion-first alone), which is
  within timing noise. Dtail has the clearly better recall under terrain error (dev2 terrain R@5 0.508 vs 0.496; d1 9 conditions
  0.895 vs 0.878), so Dtail is the layout turned on. Switching to D2 later is a one-line arm change.
- **BoQ/MegaLoc stay off in the main arm** (`no_desc: true`, as before). All results below were measured with BoQ/MegaLoc on. With
  them off, the fused list that fusion-first takes slot 1 from has fewer voters, so the recall tables below are for the test arms. The main
  arm itself is measured in points (first bullet, and "Main arm" under the ablation study). The BoQ/MegaLoc weights are now chosen: the shipped pair (boq_main + megaloc_main) stays the desc-on default (d1 exact,
  241/500 frames: top-5 recall off 0.979, shipped pair 0.988 with 2 rescued / 0 lost, T6late + MGs_lin0_long 0.979). Whether to
  turn desc on in the main arm is a separate call (desc on vs off, both without the options: dev2 exact +0.0006, real +0.0038,
  terrain +0.0336 in points).
- **Cost:** neither option adds model work. Fusion-first only reorders lists that are already computed. Dtail adds matching time only
  on photos whose top 5 all failed, inside the existing time budget.
- **No-loss rule:** neither change is loss-free at exact and real metadata in the strict sense. Fusion-first is 5 photos worse in
  points on dev2 exact (-6 points in total), and Dtail swaps single photos at exact and real. All of these sit within the timing
  noise described under "Caveats".

## Background: how the coarse stage feeds fine matching

For each photo the coarse stage builds **Q1**, a ranked list of 30 map spots where the photo might have been taken. Fine matching then
works through Q1:

- **Top 5 (ranks 1-5):** each spot is matched, and the best match wins if it has at least 145 inliers (matched point pairs that agree
  on one geometry). These spots also get a second pass and a coarser-scale retry when nothing passes.
- **Fallback (ranks 6-30):** tried only if none of the top 5 passes. A spot here needs 188 inliers.
- **Confident coarse answer:** if token search is very sure (`z_sweep` >= 6.1), the photo can be answered from coarse alone.

Q1 is built from several rankers:

- **Token search ("the sweep"):** matches DINOv2 tokens of the photo against the map. It tries 18 versions of the photo (heading
  +-10 deg, scale x0.93 / x1 / x1.07, two polarities) and keeps the best. `z_sweep` is how far its best score stands above the rest
  (a robust z-score). High z means a sharp, trustworthy peak.
- **The fused list (wRRF):** weighted reciprocal-rank fusion of all rankers. These are the reported-pose token list, CFOG fine and
  coarse (edge-orientation matching), a structure ranker, and BoQ/MegaLoc (global descriptors) when they are on. Each ranker votes
  for its top spots, and nearby votes are merged.
- **Shipped rule:** slot 1 = the sweep's best spot, slots 2-5 = the fused list's best four, then the fused list down to 30.
- **Looks:** shifted copies of rank 1. Shipped `looks: "top"` puts copies 160 m east and north in slots 2-3 and moves Q1 ranks 2-3
  to slots 4-5, so Q1 ranks 4-5 drop out of the top 5. Copies west and south go to ranks 6-7. The idea comes from comparing with another pipeline: its top 5 often held 3-4
  differently centred crops of the true place, ours one.

## Change 1: fusion-first rank 1 when token search is unsure

### Idea

Rank 1 always came from token search. No change to the descriptors or the fusion had ever moved it. But token search's confidence
is a very good signal of when it is wrong. On the older d1 logs (4,500 photos, 9 conditions) it missed rank 1 on 931 photos:

- **The error is bigger than the sweep's range** (scale30 300, yaw20 190 misses). The sweep tries only +-10 deg and x0.93-1.07.
- **Photo damage** it cannot fix: noise 154, blur 97 misses.
- **Low altitude:** 33 of 36 misses at exact metadata are below 150 m. The sweep already sits at its x1.07 edge on 77 % of exact frames.
- **Misses are far false peaks,** typically 0.9-2.6 km from the true spot. Taking the best of 18 noisy maps lets a false peak win,
  and that is exactly what a low `z_sweep` flags.

So when `z_sweep` is low, the fused vote of all rankers is a better guess for slot 1 than token search alone.

### Rule

- If `z_sweep` < `rank1_fusion_below_z`: slot 1 = fused #1, slot 2 = the sweep's best spot, slots 3-5 = the next fused spots, then the
  fused list to 30. Only the sweep's first spot is used: a second sweep spot must not slip in when the first one equals fused #1.
  These slots are before looks are added. With the shipped `looks: "top"`, the E/N looks centre on fused #1 and the sweep's spot ends
  up in slot 4.
- Otherwise: unchanged.
- **Threshold 4:** the low end of the range 4-5 suggested on the idea card. It was not tuned on dev2 or d1.
- **Token store size:** all results here use the 128-number token store. Main now uses 64 numbers (PR #5), which scores `z_sweep`
  about 0.2-0.3 lower, so at the same threshold of 4 fusion-first fires on somewhat more photos than measured here. The threshold
  is kept at 4 (not refitted); PR #5 moved the confident-answer threshold by 0.24 for the same reason.
- **Not affected:** the confident-answer rule. It fires only at z >= 6.1, where slot 1 is unchanged.
- **How often it fires** (dev2, final-dance logs): exact 46 of 500 photos, real 61, terrain 257.

### Code

`q1(sweep, reported, answers, gsd, side, z=None, fuse_below=None)`; the call site passes `z_sweep` and the arm option.

## Change 2: diagonal fallback looks ("Dtail")

### Idea

- **The looks still help, but they cost slots.** Shipped looks use 2 of the 5 top slots, which pushes Q1 ranks 4 and 5 out of the
  top 5. A recall check showed that the more looks go into the top 5, the more real candidates drop out. Putting all 4 looks in the top 5
  (tested as "D4") lost 83 photos at R@5 on dev2.
- **So Dtail keeps the top 5 as five real candidates** and moves the looks to ranks 6-9. They are tried at the start of the fallback
  stage, which runs only when no top-5 spot is accepted. The engine already does this gating in its fallback stage, so no threshold is fitted.
- **Diagonals:** NE, SW, NW, SE at 160 m (113.1 m per axis). They cover the corners that E/N/W/S leave between them.

### Code

`add_looks(q, mode, d=160.0, dirs=None)`. Each direction is normalised to `looks_m` metres from rank 1. Default `dirs` = E, N, W, S
(as before). Mode `"tail"` already existed.

## Ablation study

All recall numbers are replays: the logged ranker lists from a run are put back through the Q1 rules with and without each change.
"Hit" = a Q1 spot within 128 m of the true position. R@1 / R@5 = the share of photos with a hit in slot 1 / in the top 5. Photos
gained / lost are against the shipped rule.

**Replay check:** on dev2, the replay of the shipped rule rebuilds the exact logged top-5 list on 500 of 500 photos per condition.
On d1 (older logs) it reproduces whether the logged top 5 holds a hit on 500 of 500 photos per condition; the list itself was not
compared.

### dev2, final-dance best arm ("W": the shipped arm with the coarse adapter W weights) with BoQ/MegaLoc on (Kaggle runs, 500 photos per condition)

Conditions: **exact** = true metadata; **real** = heading off by 10 deg and scale by 10 %; **terrain** = heading 5 deg and scale 30 %.

| arm | rank 1 | looks | R@1 exact | R@1 real | R@1 terrain | R@5 exact | R@5 real | R@5 terrain | R@5 pooled |
|---|---|---|---|---|---|---|---|---|---|
| shipped | sweep | E/N in top 5 | 0.868 | 0.816 | 0.292 | 0.968 | 0.846 | 0.482 | 0.765 |
| **change 1 only** | fused if z<4 | E/N in top 5 | **0.914** (+26/-3) | **0.824** (+8/-4) | **0.358** (+42/-9) | 0.968 (+0/-0) | 0.848 (+1/-0) | 0.488 (+5/-2) | 0.768 (+6/-2) |
| change 2 only | sweep | Dtail | 0.868 | 0.816 | 0.292 | 0.968 (+1/-1) | 0.846 (+3/-3) | 0.510 (+18/-4) | 0.775 (+22/-8) |
| **changes 1 + 2** | fused if z<4 | Dtail | **0.914** | **0.824** | **0.358** | 0.968 (+1/-1) | 0.846 (+3/-3) | **0.508** (+18/-5) | **0.774** (+22/-9) |
| ablation: threshold 5 | fused if z<5 | E/N in top 5 | 0.938 (+42/-7) | 0.804 (+9/-15) | 0.374 (+56/-15) | 0.968 | 0.850 (+2/-0) | 0.490 (+8/-4) | 0.769 (+10/-4) |
| ablation: error-type switch | best single non-token ranker if z<4 | E/N in top 5 | 0.906 (+24/-5) | 0.808 (+1/-5) | 0.294 (+13/-12) | 0.970 (+2/-1) | 0.844 (+0/-1) | 0.466 (+8/-16) | 0.760 (+10/-18) |
| ablation: CFOG fine in slot 1 | CFOG fine if z<4 | E/N in top 5 | 0.906 | 0.808 | 0.294 | 0.970 | 0.844 | 0.464 (+7/-16) | 0.759 (+9/-18) |
| ablation: D2 | fused if z<4 | diagonals in top 5 | 0.914 | 0.824 | 0.358 | 0.966 (+0/-1) | 0.846 (+0/-0) | 0.496 (+10/-3) | 0.769 (+10/-4) |
| ablation: D4 | fused if z<4 | all 4 diagonals in top 5 | 0.914 | 0.824 | 0.358 | 0.916 (+0/-26) | 0.832 (+1/-8) | 0.422 (+19/-49) | 0.723 (+20/-83) |

What the ablations show:

- **Threshold 4 vs 5:** 5 gives more R@1 at exact and terrain but loses R@1 at real metadata (-6 net). 4 keeps real metadata
  positive (+4 net).
- **Error-type switch** (slot 1 = whichever single non-token ranker is most confident, BoQ/MegaLoc vs CFOG fine; or CFOG fine alone):
  worse than the fused vote on every condition. It loses R@5 under terrain error (-8 to -9 net). One ranker alone is weaker than the
  vote. The two rows match everywhere except terrain R@5 because the most confident single ranker is almost always CFOG fine.
- **Looks layout:** looks inside the top 5 cost real candidates. D4 is clearly worse, so it was dropped. D2 (two diagonals in the
  top 5) is close to E/N in recall. Dtail keeps all five candidates and has the best R@5. (D2 leads on d1 exact points; see "Points".)
- **The two changes do different jobs.** Change 1 sets R@1 and change 2 sets R@5. Change 1 adds no R@5 on top of Dtail: dev2 pooled
  0.775 with change 2 alone and 0.774 with both, d1 0.895 for both.

By altitude (dev2, changes 1 + 2 vs shipped):

| | R@1 below 1,000 m (309 photos) | R@1 1,000 m and up (191) | R@5 below 1,000 m | R@5 1,000 m and up |
|---|---|---|---|---|
| exact | 0.981 to 0.987 (+2/-0) | 0.686 to 0.796 (+24/-3) | 1.000, unchanged | 0.916 (+1/-1) |
| real | 0.939 to 0.951 (+5/-1) | 0.618, unchanged (+3/-3) | 0.958 to 0.961 (+1/-0) | 0.665 to 0.660 (+2/-3) |
| terrain | 0.408 to 0.521 (+40/-5) | 0.105 to 0.094 (+2/-4) | 0.667 to 0.715 (+15/-0) | 0.183 to 0.173 (+3/-5) |

Most of the R@1 gain at exact metadata is above 1,000 m. Under terrain error it is below 1,000 m.

### d1, older pipeline logs (9 conditions x 500 photos, from an older engine version; cluster job 806969)

| arm | R@1 pooled | R@5 exact | R@5 real | R@5 pooled |
|---|---|---|---|---|
| shipped | 0.793 | 0.968 | 0.934 | 0.878 |
| change 1 only | 0.810 (+101/-23) | 0.968 (+0/-0) | 0.934 (+0/-0) | 0.879 (+3/-0) |
| change 2 only | 0.793 | 0.982 (+7/-0) | 0.940 (+3/-0) | 0.895 (+79/-2) |
| changes 1 + 2 | 0.810 | 0.982 (+7/-0) | 0.940 (+3/-0) | 0.895 (+79/-2) |
| D2 | 0.810 | 0.968 | 0.934 | 0.878 (+2/-2) |
| D4 | 0.810 | 0.936 (+0/-16) | 0.918 (+0/-8) | 0.812 (+5/-300) |

Per condition, change 1's R@1: exact 0.928 to 0.934, real 0.918 (+2/-2), noise 0.692 to 0.760 (+36/-2), scale30 0.400 to 0.446.

### Main arm: end-term best (`endterm_best.json`) with the options off vs on

dev2, Kaggle T4, 500 photos per run, BoQ/MegaLoc off, 64-number token store. "Off" = the same arm with the three new keys removed.
All four runs share one preprocess (built by the first run), and each pair shares the same error draw.

| metadata | options off | options on | better / worse | points | wrong | zero-point answers | median / p90 time | photos at 27 s |
|---|---|---|---|---|---|---|---|---|
| exact | 0.8568 | 0.8582 | 14 / 16 | +7 | 0 / 0 | 31 / 28 | 7.3 / 10.6 s vs 6.7 / 10.2 s | 18 / 14 |
| real (heading 10 deg, scale 10 %) | 0.5726 | 0.5748 | 22 / 17 | +11 | 0 / 0 | 118 / 120 | 7.0 / 27.0 s vs 7.0 / 26.9 s | 50 / 42 |

- **Fusion-first fired** (z < 4) on 72 photos at exact (rank 1 changed on 69) and 98 at real (changed on 98).
- **Rescues from 0 points**, all from fusion-first: exact 73351bb5 (0 to 10), b72a8101 (0 to 10), 5005c724 (0 to 6); real
  77ed9d60 (0 to 6). All 1,870-2,020 m with z 2.4-3.7. With the options off all four ran out of time (27-29 s) and gave a no-match answer.
- **Drops to 0 points** (real only): 56f674de (10 to 0, z 4.33), 7b481eeb (3 to 0, z 6.46), 8686f16b (6 to 0, z 5.86). All at
  z >= 4, where fusion-first leaves rank 1 alone, so they come from the Dtail layout or from timing (a quarter of real photos run
  past 26 s).
- **The rest** are correct matches moving between 10, 6 and 3 points (exact: 15 photos 10 to 6, 11 photos 6 to 10; real: 25 of 39
  changes are 6 and 10 swaps), the same pattern Dtail showed on d1 exact.

### Points (fine matching on, organisers' scoring: 10 / 6 / 3 / 0 by error, -20 for a wrong answer)

Accuracy = mean points / 10. "Better / worse" = photos whose points went up / down against the base arm, same photos and same error
draw.

Test arms (BoQ/MegaLoc on):

| set | base arm | change 1 only | changes 1 + 2 | D2 |
|---|---|---|---|---|
| dev2 exact (Kaggle T4) | 0.8794 | 0.8782 (4 / 5) | not run | not run |
| dev2 real | 0.6414 | 0.6406 (0 / 1) | not run | not run |
| d1 exact (laptop) | 0.9500 | 0.9520 (1 / 0) | 0.9520 (5 / 7; vs change 1: 4 / 7) | 0.9572 (6 / 3; vs change 1: 5 / 3) |
| d1 real (laptop) | not finished | not run | 0.8512 | not run |

- **Wrong answers:** 0 in every finished run, except d1 real with changes 1 + 2: 2 wrong. Both are coarse-only answers (z 7.24 and
  6.21), which neither change touches. Their base-arm result is not finished.
- **Change 1 on dev2 exact:** rank 1 changed on 45 photos, and 9 changed in points, all above 1,500 m. Fine matching already tried
  the right spot in slot 2-5; the change only moves which spot gets the looks.
- **Change 1 on dev2 real:** it fired on 61 photos and changed rank 1 on 60, but only 1 photo changed in points: a 291 m photo
  (z 3.04) that went from 10 to 6, still a correct match. 0 wrong answers in both arms; 74 zero-point answers in both.
- **Dtail on d1 exact:** 7 of its 11 changes against change 1 alone are easy photos going from 10 to 6 points. Without looks in the
  top 5, the best match is slightly worse centred.
- **d1 below 150 m (287 photos):** base 0.9296, change 1 0.9331, changes 1 + 2 0.9387, D2 0.9436.
- **Time:** dev2 exact median 7.2 s and p90 10.4 s with change 1, against 7.2 s and 10.3 s for the base arm. dev2 real: median
  7.4 s vs 7.5 s; photos at the 27 s deadline 44 vs 40. Laptop times are not
  comparable between runs (other jobs shared the GPU).

## Caveats

- **Small points differences.** On the Kaggle T4, 9-67 photos per run hit the 27 s deadline. Differences of a few photos are within
  that noise. No confidence interval yet.
- **The test arms have BoQ/MegaLoc on** (`no_desc: false`); the end-term best arm, as merged here, has them off. On these runs desc on vs off
  (without the two options) gave: dev2 exact +0.0006 (1 / 1), real +0.0038 (10 / 6), terrain +0.0336 (37 / 15); d1 exact +0.008
  (4 / 1). The pair is settled (shipped boq_main + megaloc_main, see `AUDIT/review/01_coarse.md` 15c); turning desc on is not
  part of this PR.
- **Laptop d1 map.** The d1 points runs use a uint8 copy of the map (`ref.tif`) and laptop models. Arms compare with each other, but
  the absolute scores do not match PARAM's d1.
- **d1 recall comes from older logs.** The d1 recall tables use logs from an older engine version, not this final-dance engine.
- **Recall undercounts Dtail.** It does not count the looks at ranks 6-9. A look rarely sits within 128 m of the truth, but its crop can
  contain it.
- **Dtail side effects:**
  - Looks at ranks 6-9 do not get the second pass or the coarser-scale retry that top-5 spots get.
  - They use fallback time before Q1 ranks 6+.
  - Q1 ranks 26-30 drop off the 30-spot list.
- **Older hint:** on the 9 Nov engine, E/N/W/S looks in the "tail" position gave +0.0004 over no looks, while the shipped "top"
  position gave +0.026.
- **dev2 is one draw of real and terrain error;** d1's conditions are synthetic.

## Testing

- `python current_best/engine/tests/check_rank1_looks.py` prints `check_rank1_looks ok`. It runs on synthetic spots and checks:
  - Q1 with the option off equals the old Q1;
  - fusion-first changes slots 1-2 only below the threshold;
  - the shipped looks are unchanged;
  - Dtail keeps the top 5 and puts the diagonals 113.1 m per axis at ranks 6-9.
- **On 200 logged d1 frames,** the patched code with options off gives the same Q1 as the unpatched code, and fusion-first fires on 51.
- **Smoke test in every Kaggle run** (run notebooks are kept outside this repo):
  - BoQ/MegaLoc lists present if and only if desc is on;
  - rank 1 unchanged at z >= threshold;
  - look offsets as configured.
- **Per-frame logs of the dev2 exact run with change 1** match the replay's predicted Q1 (top 5 on 500 of 500 photos).

## Files

- `current_best/engine/nadirx/coarse.py`: `q1()` and `add_looks()` options, call site.
- `current_best/engine/tests/check_rank1_looks.py`: self-check.
- `current_best/engine/tools/param/arms/endterm_best.json`: end-term best arm, both options turned on (BoQ/MegaLoc unchanged, off).
- Test arms (optional): `current_best/engine/tools/param/arms/g20_best_w_{dev2,d1}_desc*.json`.
  - `_desc` = base with BoQ/MegaLoc on;
  - `_ff4` = change 1;
  - `_ff4_dtail` = changes 1 + 2;
  - `_ff4_d2` = the D2 ablation.

## Not in this pull request

- Turning BoQ/MegaLoc on in the main arm (weights settled: shipped boq_main + megaloc_main). T6late + MGs_lin0_long stays a candidate
  only for wrong metadata, untested inside final-dance.
