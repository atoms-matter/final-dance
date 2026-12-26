This pull request turns BoQ and MegaLoc (the two global-descriptor rankers, "desc") back on in the end-term best arm
(`current_best/engine/tools/param/arms/endterm_best.json`). It is a one-key change:

```json
"no_desc": false
```

No code changes. The weights are the ones already shipped: photo side `boq_main` + `megaloc_main`, map side the stock bank. The map
preprocess already builds the bank whenever the arm's config does not set `no_desc` (`nadirx/preprocess.py`, `--bank auto`), so no
preprocess flag changes either.

PR 6 (fusion-first rank 1 + Dtail looks) said BoQ/MegaLoc stay off there "with a plan to turn them on once the weights to ship are
chosen". The weights are now chosen (section "Which BoQ/MegaLoc weights"), so this is that follow-up.

## Results first

- **The main arm on current main, points (dev2, Kaggle T4, 500 photos, desc off vs on, same photos and error draw):**
  _pending: runs `adios07/dev2-dm-a..f` on main a0b11cc (128-number token store), see "Main arm" below._
- **Earlier evidence, same final-dance engine, adapter W arm, desc off vs on (no PR 6 options), points:**
  - dev2 exact: 0.8788 to 0.8794, +0.0006 [-0.0018, +0.0036], 1 better / 1 worse.
  - dev2 real (heading 10 deg, scale 10 %): 0.6376 to 0.6414, +0.0038 [-0.0040, +0.0120], 10 better / 6 worse.
  - **dev2 terrain (heading 5 deg, scale 30 %): 0.4758 to 0.5094, +0.0336 [+0.0120, +0.0558], 37 better / 15 worse.** The interval is
    clear of 0.
  - d1 exact (laptop): 0.9420 to 0.9500, +0.0080 [+0.0000, +0.0188], 4 better / 1 worse; wrong answers 1 to 0.
  - 0 wrong answers in all six dev2 runs.
- **Recall (top 5 within 128 m), same runs:** dev2 exact 0.968 to 0.968 (+0 / -0), real 0.836 to 0.846 (+6 / -1), terrain
  0.468 to 0.510 (+30 / -9, interval [+0.018, +0.066]); d1 exact 0.980 to 0.988 (+4 / -0).
- **No loss at exact metadata:** recall at exact is unchanged on dev2 and higher on d1; exact points move by one photo either way on dev2.
- **Cost:** about 0.1 s more coarse time per photo (median; 0.3-0.4 s at p90) on the Kaggle T4, and the map bank on disk (see "Cost").

## Background: what BoQ and MegaLoc do in the coarse stage

The coarse stage turns one drone photo into Q1, a ranked list of 30 map spots that fine matching then checks. Several rankers each
propose spots, and weighted reciprocal-rank fusion (wRRF) merges their lists:

- token search (DINOv2 patch tokens swept over the map; gives slot 1 and the confidence `z_sweep`);
- CFOG fine and CFOG coarse (edge-orientation matching);
- a structure ranker;
- **BoQ and MegaLoc** (when on): each turns the photo into one vector and finds the nearest map windows in a prebuilt bank. Their two
  lists are summed into one "desc" vote in the fusion.

Fine matching tries the top 5 first (accepts at 145 inliers), then ranks 6-30 only if none of the top 5 is accepted (accepts at 188).
So a ranker matters for points when it puts the right spot into the top 5 that the others missed.

## Idea: why turn them on

- **They look at the photo differently from token search.** Token search matches patch tokens at a fixed scale and heading taken
  from the metadata. BoQ and MegaLoc compare whole-window descriptors that were trained to be robust to viewpoint, so when the
  heading or height is wrong they still find the place more often. That is exactly where token search fails: under terrain-type
  error (30 % scale), dev2 top-5 recall is only 0.468 without them.
- **They were switched off for storage, not for accuracy.** The audit of 19 Nov turned them off because the banks were large
  (`coarse.py`: "~118 GB of ~278 GB at 100 x 100 km") and, alone, they added the truth to the top 5 on 2 of 500 dev2 frames at exact
  metadata. The storage limit is now the 512 GB NVMe on the Orin NX (no separate coarse cap since 26 Nov), and the error-metadata
  runs above show where they pay.
- **At exact metadata they cost nothing.** The fused list already has the right spot in the top 5 on 96.8 % of dev2 photos; desc
  neither adds nor removes any of them there.

## Which BoQ/MegaLoc weights

Settled 2-3 Dec (`AUDIT/review/01_coarse.md` sections 13-15c): keep the shipped pair.

| d1 exact, final-dance W arm, 500 photos | R@1 | R@5 | R@5 vs off |
|---|---|---|---|
| desc off (as shipped) | 0.964 | 0.980 | |
| **shipped pair (boq_main + megaloc_main)** | 0.964 | **0.988** | **+0.008 [+0.002, +0.016], +4 / -0** |
| boq_main alone (trained without d1) | 0.964 | 0.988 | +0.008, same 4 photos |
| megaloc_main alone | 0.964 | 0.988 | +0.008, same 4 photos |
| T6late + MGs_lin0_long (newer heads) | 0.964 | 0.982 | +0.002, +1 / -0 |

All 4 photos the shipped pair rescues are below 150 m. The newer heads rescue 1 of them and nothing else at exact, so they do not
replace the shipped pair. (Their points in that run, 0.928 vs 0.950, are not a fair comparison: without a prebuilt bank their map
side was embedded during the run, and all 15 photos where they did worse ran past the time budget.) They remain a candidate for
wrong metadata only, untested inside final-dance.

## Ablation study

### dev2, final-dance adapter W arm (`g20_best_w_dev2` vs `g20_best_w_dev2_desc`), Kaggle runs, 500 photos per condition

Recall from the logged lists, replayed with final-dance's own fusion (rebuilt Q1 = logged Q1 on 500/500 photos; replayed "off" =
the real desc-off run on 500/500).

| dev2 | off R@5 | shipped pair | boq_main alone | megaloc_main alone |
|---|---|---|---|---|
| exact | 0.968 | +0.000 (+0 / -0) | +0.002 | -0.002 |
| real | 0.836 | +0.010 [+0.000, +0.022], +6 / -1 | +0.008 | +0.008 |
| terrain | 0.468 | **+0.042 [+0.018, +0.066], +30 / -9** | +0.052 | +0.034 |

R@1 is unchanged by desc (0.868 exact, 0.816 real, 0.292 terrain): desc never takes slot 1 in this arm, it only changes slots 2-5.

| dev2 points | desc off | desc on | change [95 % interval] | better / worse | wrong |
|---|---|---|---|---|---|
| exact | 0.8788 | 0.8794 | +0.0006 [-0.0018, +0.0036] | 1 / 1 | 0 / 0 |
| real | 0.6376 | 0.6414 | +0.0038 [-0.0040, +0.0120] | 10 / 6 | 0 / 0 |
| terrain | 0.4758 | 0.5094 | **+0.0336 [+0.0120, +0.0558]** | 37 / 15 | 0 / 0 |

### Other descriptor heads on dev2 (replay on PARAM rows, top-5 change vs off, for context)

| seat | exact | real | terrain |
|---|---|---|---|
| shipped pair | -0.006 | +0.012 | +0.026 |
| boq_main + MGs_lin0_long | -0.002 | +0.010 | +0.038 |
| T6sview + MGs_lin0_long | -0.004 | +0.010 | +0.040 |
| T6late alone | -0.002 | +0.004 | +0.026 |

Every seat helps under error; none clearly beats the shipped pair at exact, which is where the no-loss rule applies.

### d1 (laptop, final-dance W arm, exact metadata)

- Recall: see the table under "Which BoQ/MegaLoc weights".
- Points: off 0.9420, on 0.9500, +0.0080 [+0.0000, +0.0188], 4 better / 1 worse. Changed photos: three at about 100-110 m (no match
  or a -20 wrong answer becoming a 10-point match), one at 350 m 6 to 10, one at 350 m 10 to 6. Wrong answers 1 (off) to 0 (on).

### With PR 6's options on (BoQ/MegaLoc on in all arms; for completeness)

PR 6's options were measured on top of desc on. With desc on, fusion-first has BoQ/MegaLoc in the fused list it takes slot 1 from.
dev2 points, desc on: base 0.8794 exact / 0.6414 real; fusion-first 0.8782 / 0.6406.

### Main arm: end-term best (`endterm_best.json`, current main a0b11cc) with desc off vs on

_Pending. Kaggle runs `adios07/dev2-dm-a..f`: one shared preprocess (128-number token store and BoQ/MegaLoc bank built from main
a0b11cc), then desc off vs on at exact, real and terrain metadata. This table will be filled when they finish._

| dev2 | desc off | desc on | better / worse | points | wrong | over 27 s |
|---|---|---|---|---|---|---|
| exact | | | | | | |
| real | | | | | | |
| terrain | | | | | | |

## Cost

- **Time (Kaggle T4, W arm, 500 photos per condition):** BoQ + MegaLoc take 0.10-0.11 s per photo (median), 0.36-0.38 s at p90.
  Coarse total goes from 0.78-0.83 s to 0.93-0.96 s median. Photos past the 27 s deadline: exact 9 vs 9, real 40 vs 31, terrain 67 vs 63
  (on vs off). No Orin NX timing for desc exists yet.
- **Storage:** the bank holds one BoQ and one MegaLoc vector per map window at 5 window sides (256-4096 m). On d1 the final-dance bank
  is 3.3 GB next to 3.6 GB of token store. At 100 x 100 km the audit's estimate is about 118 GB of about 278 GB total (`coarse.py`
  comment); the full_v record was 67.5 GB. Both fit the 512 GB NVMe. _dev2 bank size from the main-arm runs: pending._
- **Preprocess time:** the bank adds to map preprocessing (d1 laptop: bank 256 m side 33 min, 512 m 10 min).

## Caveats

- **Arm differences.** The earlier evidence is the W arm without PR 6's options; the main arm now has them, plus the abstention
  preset. The main-arm runs above are the direct measurement.
- **Simulated error flatters desc a little.** In simulated-error runs the descriptor window size comes from the true height, so a
  30 % height error does not change the window. On the board it can push the window into the next size bucket. The terrain gain is an
  upper bound.
- **Timing noise.** On the Kaggle T4, 9-67 photos per run hit the 27 s deadline; differences of a few photos are within that noise.
- **dev2 is one draw of real and terrain error.**
- **Laptop d1 map** (uint8 copy): d1 arms compare with each other, not with PARAM's d1.

## Testing

- Every Kaggle run has a 5-photo smoke gate: BoQ/MegaLoc lists present if and only if desc is on; PR 6's rank-1 and look gates.
- Replays rebuild the logged Q1 on 500/500 photos per condition, and the replayed "off" Q1 equals the real desc-off run on 500/500.

## Files

- `current_best/engine/tools/param/arms/endterm_best.json`: `no_desc` true to false; comment updated.

## Not in this pull request

- `endterm_ours_no_abstention.json` (the Orin run script's default arm, `tools/orin/run_set.sh`) keeps `no_desc: true` and does not
  have PR 6's options either.
- Splitting BoQ and MegaLoc into two separate votes (IDEA-524, `AUDIT/review/01_coarse.md` 15d): a trade (terrain up, 3-4 photos
  lost at real), points not run.
- Newer descriptor heads (T6late, MGs_lin0_long): candidate for wrong metadata only.
