# Changes waiting for the next pull request

This file collects every change we plan to put into one pull request on this repo. Each entry says what changes, where, how to turn
it on, what we measured, and what is still open.

**Status (3 Dec):** both changes below are opened as pull request #6 (branch `coarse-fusion-first-dtail`), with end-term arm
points results in `docs/PR_DESCRIPTION.md`.

Both changes below are new options in `current_best/engine/nadirx/coarse.py`. They are off by default, so the shipped arm behaves
exactly as before until an arm file turns them on. Check: `python current_best/engine/tests/check_rank1_looks.py` prints
`check_rank1_looks ok`.

## 1. Rank 1 from the fused list when token search is unsure

**What it does.** The coarse stage hands fine matching a ranked list of map spots (Q1). Today slot 1 is always token search's best
spot. Token search also gives a confidence score, `z_sweep`. When `z_sweep` is below 4, slot 1 now takes the fused list's best spot
(weighted reciprocal-rank fusion of all rankers, wRRF), and token search's best spot moves to slot 2. When `z_sweep` is 4 or more,
nothing changes.

- Option: `"rank1_fusion_below_z": 4.0` in the arm file. Leave it out (or `null`) for the old behaviour.
- Code: `q1()` takes `z` and `fuse_below`; the call site passes `z_sweep` and the option.
- Why 4: the threshold comes from the idea card (N-1155, range 4-5), not from tuning on our judge sets.
- The confident-answer rule (answer from coarse alone at z >= 6.1) is not affected: it only fires above 4, where slot 1 is unchanged.

**Measured so far** (photos gained / lost against the shipped arm; R@1 and R@5 = right spot within 128 m in slot 1 or the top 5).

| set | R@1 | R@5 | points (fine matching on) |
|---|---|---|---|
| dev2 exact | 0.868 -> 0.914 (+26/-3) | 0.968 (+0/-0) | 0.8794 -> 0.8782 (4 better / 5 worse) |
| dev2 real (heading 10 deg, scale 10 %) | 0.816 -> 0.824 (+8/-4) | 0.846 -> 0.848 (+1/-0) | running |
| dev2 terrain (heading 5 deg, scale 30 %) | 0.292 -> 0.358 (+42/-9) | 0.482 -> 0.488 (+5/-2) | not run |
| d1 exact | 0.928 -> 0.934 (old logs) | +0/-0 | 0.9500 -> 0.9520 (1 better / 0 worse) |

dev2 recall is a replay on the final-dance logs with BoQ/MegaLoc on (rebuilds the logged top 5 on 500/500 frames per condition); d1 recall is from older logs. Points runs: Kaggle (dev2) and
laptop (d1). So far the large R@1 gain does not turn into points, because fine matching already tries all top-5 spots. The points
differences are a few photos either way; on the Kaggle T4, 9-67 frames per run hit the 27 s deadline, so differences this small are
within timing noise (no confidence interval yet). dev2 exact loses 6 points in total (5 photos worse), so the no-loss rule at exact
metadata is not met in the strict sense.

## 2. Diagonal extra looks, tried only when the top 5 fail ("Dtail")

**What it does.** Today (`looks: "top"`) two of the top-5 slots are copies of rank 1 shifted 160 m east and north. Dtail keeps the
top 5 as five real candidates and puts four copies of rank 1 shifted 160 m along the diagonals (NE, SW, NW, SE; 113.1 m per axis) at
ranks 6-9. Fine matching tries ranks 6-30 only when no top-5 spot passes its accept threshold (145 inliers), and then needs 188.

- Options: `"looks": "tail"` and `"looks_dirs": [[1, 1], [-1, -1], [-1, 1], [1, -1]]`. Leave `looks_dirs` out for E/N/W/S.
- Code: `add_looks()` takes `dirs`; each look is `looks_m` metres from rank 1.

**Measured so far**, with change 1 on as well. R@5 is against the shipped Q1; points are against change 1 alone (F+EN) and the
BoQ/MegaLoc-on baseline (B0). D2 = change 1 with the diagonals inside the top 5 instead (`looks: "top"` + diagonal `looks_dirs`).

| set | Dtail R@5 | D2 R@5 | Dtail points | D2 points |
|---|---|---|---|---|
| dev2 exact | 0.968, +1/-1 | 0.966, +0/-1 | running | not run |
| dev2 real | 0.846, +3/-3 | 0.846, +0/-0 | not run | not run |
| dev2 terrain | 0.482 -> 0.508 (+18/-5) | 0.496 (+10/-3) | not run | not run |
| dev2 pooled | 0.765 -> 0.774 (+22/-9) | 0.769 (+10/-4) | | |
| d1 exact | 0.968 -> 0.982 (+7/-0, old logs) | 0.968 (+0/-0) | 0.9520 = F+EN 0.9520 (4 better / 7 worse); B0 0.9500 | **0.9572** vs F+EN (5 better / 3 worse) |
| d1 real | 0.934 -> 0.940 (+3/-0, old logs) | 0.934 | 0.8512, 2 wrong; pair not finished | running |
| d1, 9 conditions (old logs) | 0.878 -> 0.895 (+79/-2) | 0.878 (+2/-2) | | |

- On dev2, Dtail's recall gain is all on terrain error; at exact and real it swaps single photos.
- d1 exact points: 7 of Dtail's 11 changes against F+EN are easy frames going from 10 to 6 points once the looks leave the top 5. D2,
  which keeps two looks in the top 5, is the best arm on d1 exact so far.
- The 2 wrong answers on d1 real are coarse-only answers (z 7.24 and 6.21), which neither change touches; open is only whether the
  baseline's fine stage rescues those frames.
- Side effects of Dtail: looks at ranks 6-9 never get the two-pass or gsd retry that top-5 spots get; they use fallback time before
  Q1 ranks 6+; Q1 ranks 26-30 drop off the 30-spot list. Recall does not count the looks at ranks 6-9.
- Older hint: on the 9 Nov engine, E/N/W/S looks in this "tail" position gave no gain over no looks (+0.0004), while the shipped
  "top" position gave +0.026.

## 3. Optional: BoQ and MegaLoc as two separate votes (IDEA-524; user undecided, 3 Dec)

What: with BoQ/MegaLoc on, the fusion now gets one `desc` list (BoQ + MegaLoc z-summed) at weight 2. The option gives BoQ's list and
MegaLoc's list their own vote at weight 1 each (total descriptor weight unchanged), both on the window radius. Nothing fitted.

Recall (replay on final-dance's own logged lists, `AUDIT/review/split_desc_replay.py`; gate 500/500 on the old-rule runs), top-5, split vs
the z-summed vote: d1 exact 0.988 vs 0.988 (0/0); dev2 exact 0.970 vs 0.968 (+1/-0); dev2 real 0.844 vs 0.846 (+1/-2, CI [-0.010,+0.004]);
d1 real 0.936 vs 0.942 (+0/-3, CI [-0.014,+0.000]); dev2 terrain 0.532 vs 0.510 (+15/-4, CI [+0.004,+0.038]). Top-1 under the PR rule:
dev2 terrain 0.366 vs 0.358, others within 0.002.

Reading: a trade. Helps under terrain error, loses 3-4 frames at real metadata (CIs touch 0), ties at exact. The terrain number is an upper
bound (the descriptor window side comes from the true height in simulated runs). Points not measured. Write-up: `AUDIT/review/01_coarse.md` 15d.

Engine work if picked: `coarse/fusion.py` WEIGHTS gets `boq=1, megaloc=1` in place of `desc=2` and WINDOW_RANKERS adds both; the
coarse step must pass the two lists (already computed and logged) to the fusion instead of the summed one. Only matters with desc on.

## Open before merging

- Optional change 3 (split votes): points not run; adopt or drop is the user's call.
- Points for both changes on dev2 real and terrain, and the d1 real runs paired with the baseline.
- The 2 wrong answers on d1 real with Dtail: check whether the baseline's fine stage rescues them.
- Dtail vs D2: so far D2 leads on d1 exact points and Dtail on dev2 terrain recall; dev2 points decide which layout goes in.
- BoQ/MegaLoc on vs off, points (dev2, desc on minus off): exact +0.0006 (1 / 1), real +0.0038 (10 / 6), terrain +0.0336 (37 / 15);
  d1 exact +0.008 (4 / 1).
- Which arm ships: the test arms run with BoQ/MegaLoc on (`no_desc: false`); the shipped arm has them off. The settle-fd-descriptor
  session (2 Dec) recommends desc on as the base arm (recall on vs off: dev2 exact +0.000, real +0.010, terrain +0.042; d1 exact
  +0.008). Pair settled 2-3 Dec: keep the shipped boq_main + megaloc_main as the desc-on default (d1 exact, final-dance W arm, full 500
  frames: top-5 recall off 0.980, shipped pair 0.988 with 4 rescued / 0 lost, T6late + MGs_lin0_long 0.982 with 1 rescued; its points
  drop is from on-the-fly map embedding over the 30 s budget, not counted). T6late + MGs_lin0_long
  stays a candidate only for wrong metadata, untested in final-dance. Write-up: `AUDIT/review/01_coarse.md` 15c. Desc on/off in the
  shipped arm: user decides.
- Test arms: `tools/param/arms/g20_best_w_{dev2,d1}_desc*.json` (`_desc` = baseline with BoQ/MegaLoc on, `_ff4` = change 1,
  `_ff4_dtail` = changes 1 + 2, `_ff4_d2` = change 1 with diagonals in the top 5). Results and scripts:
  `/media/adios/Osi/runs/rank1_dyn/`.
