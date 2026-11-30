# Final pipeline, 24 Nov 2026: g20_tiltsel + best abstention preset

Teammate's Nadir `current-best-1123` (e3d1afc, arm `g20_tiltsel`, engine identical to PARAM `audit_1121/engine_tiltpf2`) with the
best abstention preset of abstention-layer branch `best-abstention-24-11-26` (`configs/abstention_best.json`: v5 rescue + swap + ivw4).

Arms (PARAM paths; the two of a pair differ only in `dem_dir`):

| arm | what |
|---|---|
| `tools/param/arms/g20_best_dev2.json`, `g20_best_d1.json` | **final pipeline, DEM on** |
| `tools/param/arms/g20_best_nodem_dev2.json`, `g20_best_nodem_d1.json` | final pipeline, DEM off (no `dem_height`, `dem_dir`, `image_tilt_dem*`, `dem_gate_m`, take-off check) |
| `g20_log_*`, `g20_nodem_log_*` | the logging arms the numbers come from (layer on, no rule) |

## Scores (PARAM job 811176; each preset replayed exactly offline from one logging run)

| | dev2 (500) | d1raw (500) | truth hidden: false answers dev2 / d1 |
|---|---|---|---|
| DEM on, g20 alone | 0.8714 (0 wrong) | 0.9368 (1 wrong) | 1 / 5 |
| **DEM on, final pipeline** | **0.8766** (+26 pts, 17 / 11) | 0.9348 (-10 pts, 3 / 7) | 1 / 5 |
| DEM off, g20 alone | 0.8370 (0 wrong) | 0.9284 (1 wrong) | 1 / 4 |
| DEM off, final pipeline | 0.8386 (+8 pts, 19 / 18) | 0.9280 (-2 pts, 9 / 11) | 1 / 4 |

None of the layer's changes is significant (sign test p 0.34-1.0); it adds no wrong answer and no truth-hidden false answer. The
teammate reports 0.8798 / 0.9388 for g20 alone (DEM on); our run is 0.0084 / 0.0020 lower, not investigated.

hif_best (2,034 synthetic frames, 18 sites; PARAM job 811177, tags `fnn_hb*`) on the final arm `lap_final13_g3` with DEM **and
declination** off: 0.8391 alone, 0.8580 with the best preset (+0.0188, 148 / 52, p < 0.001), 27 truth-hidden false answers either way.
That run measures the layer, not a shippable pipeline (see below).

## Legitimacy review (24 Nov)

**No cheating found.**
- The truth is never read when a frame is decided. Runtime reads of `lat_gtruth` are only: the truth-masked test (`MASK`), the logging
  record (positions stored as offsets from the truth; every rule uses only distances between candidates, so a shift changes nothing),
  and `NADIR_ORACLE_OFF_M` (an oracle benchmark switch, unset in every arm here).
- The search centre is honest on every scored set. The pipeline searches around `lat_sc`; in every set used here `lat_sc` was moved
  100 m to 5 km from the truth (dev2 median 3.4 km, hif_best 3.5 km, held-out sets 3.1-3.8 km; never 0). Only `hif_d1truth` has the
  truth as its centre, and it is not used.
- No information crosses frames: no module-level state, no answer history; RANSAC is seeded from the matches, not the file name.
- The offline replay uses the truth only to tie a logged answer to its candidate (within 2 m). The P0 + v5 + swap GPU run matched its
  replay exactly on dev2 and d1 (jobs 810905-810908).

**Where the numbers are optimistic (overfitting risk):**
1. **dev2 is partly in-sample for g20's pose layer.** The teammate chose the pose additions on dev2 spatial folds (19-21 Nov) and fitted
   the per-frame tilt weight constants (`cal`, `s_imu`) on dev2 (Nadir `docs/audit-1123/AUDIT_1123.md`). Their 5-fold check keeps 96 % of
   the tilt-weight gain overall (+0.0413 of +0.0429) but 76 % at 1 km and above. So the tilt weights alone make dev2 about 0.002 high;
   the other pose choices made on dev2 folds (compass guard, roll slope, fusion gate) are not sized, so the true optimism is larger. d1 was replayed after the
   constants were fixed, but has been used as an adoption gate several times.
2. **d1's search centre is closer than the contest rule:** median 2.6 km and 46 % within 2.5 km (uniform 5 km disc: 3.5 km, 25 %).
   d1 is somewhat easier than the real test.
3. **Our layer** was fitted on C1 (9 HyTES sites + P4 val, exact and wrong metadata); dev2, d1 and hif_best were never used for a fit.
   One disclosed exception: Aakash put averaging into the position family after seeing plain means on dev2 / d1 (`docs/ABSTENTION_V5.md`).
4. **hif_best with declination off is a per-dataset switch.** Its synthetic yaw is already true north; real dev2 yaw is magnetic, so the
   shipped pipeline keeps declination on. The 0.8580 shows the layer's gain on new ground, not the score of what we ship.
5. **DEM on** uses preloaded GLO-30 tiles per region. Allowed if declared and prepared in the advance window, but the DEM-on numbers
   depend on it (+0.034 dev2, +0.008 d1).

**Not verified:** the final pipeline as one GPU run (only replays); Orin NX timing (A100 median 4.6 s per frame, CPU-bound).

## Reproduce

```bash
P=/home/anirban/dev/idea-forge/param_data      # copies of PARAM eval/results/<tag> and eval/sets
ln -sfn g20_dev2_masked3k $P/results/g20_dev2_masked; ln -sfn g20nd_dev2_masked3k $P/results/g20nd_dev2_masked
for t in g20_dev2 g20 g20nd_dev2 g20nd; do
  python3 eval/v4_replay.py $P/results --tag $t --metadata-root $P/sets --c1 $P/universal_ar_data/c1 --arms ag_v5_swap aakash_v5 ag_v5_swap_ivw4
done
```

## hif_best on this pipeline (26 Nov, PARAM jobs 811977 / 811978, DEM off: no DEM tiles for these sites)

| hif_best (2,034) | g20 alone | + best preset | wrong | truth hidden, > 8 sigma off |
|---|---|---|---|---|
| **declination on (shipped setting)** | 0.4912 | **0.4964** (+0.0052, 72 / 27) | 6 -> 10 | 20 -> 20 |
| of which US + Italy (1,115) | 0.8558 | 0.8675 | 0 -> 1 | |
| of which South Africa (919) | 0.0489 | 0.0461 | 6 -> 9 | |
| declination off (hif_best only, not shippable) | 0.8391 | 0.8583 (+0.0191, 149 / 52) | 0 -> 0 | 27 -> 27 |

South Africa collapses with declination on because hif_best's synthetic yaw is already true north and the step adds about -25 deg;
the compass guard cannot recover that. Real dev2 yaw is magnetic, so the shipped setting stays on. With the yaw broken, the swap adds
wrong answers (6 -> 10; v4 + ivw4 without the swap: 7): a warning that the swap trusts the coarse rankers, which share the bad heading.
Tags `g20nd_hb*` and `g20nn_hb*`.
