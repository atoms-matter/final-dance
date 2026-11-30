# Best result so far

## Current best (dev-best, tag dev-best-0.8675): dev-best-0.841 + three kept changes

Config: package defaults + `{"crop_rule": "tile_footprint", "trt_backbone": "<batch-1 backbone engine built on this GPU>"}` (`scripts/trt_backbone.py`, `scripts/orin/rebuild_engines.sh`). Nothing else is switched on. Stage-by-stage description and every experiment since dev-best-0.841: `EXPERIMENTS.md`.

| set | before (dev-best-0.841 code, same config) | now | s / image (before -> now) |
|---|---|---|---|
| Thermal-UAV held-out 200, 5 km prior | .8525 / 175 / 1 | **.8675 / 178 / 1** | 4.4 -> 3.7 |
| Thermal-UAV small 200, 5 km prior | .7005 / 154 / 3 | **.779 / 166 / 2** | 4.4 -> 5.5 |
| d1 500 (organiser dev, colour map), no prior | .838 / 439 / 0 | **.841 / 441 / 0** | 2.5 -> 3.3 |
| Cartosat-3 stand-in (d1 frames, pan band, fine map on), no prior | .813 / 428 / 0 | **.818 / 431 / 0** | 3.5 -> 3.7 |
(score / answered / wrong; "before" re-run with the same code and config, only the scale gate on; timings are noisy, the laptop was shared. The earlier tag result for d1 was .841 / 441 / 0 measured on a different run.)

What changed and why:
- **Homography scale test of the geometry gate off** (`gate_scale_check false`, rotation test stays): the only change that moves scores. It removed no wrong candidate in 900 frames (held-out, small, d1) and rejected correct ones (H scale 1.3-1.5 on a few Thermal-UAV frames); contest heights are above take-off, so terrain moves the scale.
- **Single-band (panchromatic) reference read as grey x3**: the Cartosat-3 reference is one band and the old reader (bands 1-3) crashed on it. No score change on colour maps.
- **Off-by-default switches** (`boresight_k`, `gsd_retry`, `dense_windows`, `scripts/coregister_s2.py`): not in the best config. Retry and dense windows are neutral on both held-out sets and help only d1-type frames (+0.01); `boresight_k` is fitted on d1 and airframe-specific; the co-registration tool is tested only on injected shifts. Numbers in `EXPERIMENTS.md`.
- Not included: the teammate branch's abstention model (7 wrong on held-out, fitted on d1), XoFTR (7 of 7 held-out answers wrong), eRoMa (no held-out run of its own).

Caveats: held-out is the two Thermal-UAV sets (different camera and map, 208-329 m); d1 and the stand-in are the dev map, so they are reported but were not used to choose these settings; nothing is validated above 350 m. The old tuning caveats below still apply.

## IR (Thermal-UAV): the default pipeline, `./run`

400 dev queries (`queries_ir_small` + `queries_ir_heldout`, 200 each, city1 + village1, day + night), one reference map (`ref.tif`, 12.4 x 8.5 km), each run with a 5 km prior and without one (whole map): 800 query-runs.
Official scoring (`nadir/scoring.py`): sigma = sqrt(8^2 + (3 GSD)^2) = 8.01 m here; error <= 1 / 2 / 4 / 8 sigma = +10 / +6 / +3 / 0, beyond 8 sigma -20, no match 0; accuracy = points / (10 x queries). Laptop RTX 4060 (8 GB).

Settings (`nadir/ir_default.py`):
- Retrieval: G flat = one weighted RRF (k = 60) of MegaLoc + shared-backbone VLAD (fp32, deterministic, descriptor x2), CFOG 2 m, CFOG 4 m, structural ranker; 256 m tiles; top-20.
- Matching: top-5 tiles as 600 m crops at 0.5 m/px, MINIMA-LoFTR fp16 on 640 x 480 windows, early exit at 60 inliers, `homography_ok` (local area scale 0.2-5, no flip, convex, centre inside the tile). Accept at >= 35 inliers.
- Fallbacks: best top-5 under 35 -> ranks 6-20; still unanswered -> ranks 1-20 with one centred window each.
- Output: UAV position = ground point under the image centre minus the camera ray offset (yaw/pitch/roll, height AGL); on Thermal-UAV (stabilised camera) this is the image-centre point.
- Hard budget of 28 s per image for everything; a timeout is a no-match row.

End-to-end, `./run` on all 800 query-runs (`scripts/run_e2e_all.sh`, `scripts/score_e2e_full.py`):

| Run | accuracy | answered | no match | wrong (> 8 sigma) | deadline hits | err p50 / p95 | s/image mean (max), incl. retrieval | startup |
|---|---|---|---|---|---|---|---|---|
| small, prior | 0.8085 | 170 | 30 | 0 | 1 | 2.9 / 14.8 m | 7.6 (29.0) | 88 s |
| small, no prior | 0.7535 | 156 | 44 | 0 | 0 | 2.8 / 10.3 m | 9.8 (27.4) | 43 s |
| held-out, prior | 0.8510 | 177 | 23 | 1 | 1 | 3.0 / 7.9 m | 7.1 (29.0) | 86 s |
| held-out, no prior | 0.7900 | 165 | 35 | 1 | 0 | 3.0 / 7.6 m | 8.7 (27.4) | 38 s |
| **pooled (800)** | **0.8007** | 668 | 132 | 2 | 2 | 3.0 / 9.9 m | 8.3 | |

The overnight replay of saved matcher outputs scored 0.781 (baseline) and 0.794 (with the centre fallback). The live program is +0.7 to +1.9 points above it: same inputs (queries and crops pixel-identical), but the saved matches come from an older torch / OpenCV / kornia stack and a few borderline queries flip at the 35-inlier threshold. `./run` repeats bit-identically.

## Settled decisions

- Matcher: MINIMA-LoFTR over XoFTR and EDM, at 2-3x the time of EDM. Windows kept: matching a whole crop at once fails (median 5 inliers).
- 600 m crops + fp16 + early exit instead of 800 m fp32: 3x faster for -0.3 legacy pts/q. Fallback on ranks 6-20 kept (0.649 without it vs 0.730 on the old reference).
- Retriever: G flat equals G nested in accuracy (0.773 vs 0.770) and needs one fusion pass; old reference RRF(CFOG 4 m, MegaLoc + VLAD) 0.730 -> G flat 0.785 on the replay.
- Homography check on the local area scale: the old det-based check rejected 10 correct answers.
- No scale / rotation / best-vs-next gates: they do not separate correct from wrong answers.
- Accept 35 over 30: 30 scores 0.006 higher but 3 more wrong answers of 800.
- fp32 deterministic retrieval (identical top-20 lists run to run), VLAD codebook seeded.

## Caveats

- Thresholds, fallbacks and the retriever were tuned on the same 400 queries they are scored on; expect lower accuracy on unseen queries.
- Thermal-UAV is stabilised (pitch -90, roll 180, only yaw varies), so the attitude correction of the output point is untested; it is low and narrow (altitude 208-329 m, 35.4 deg FOV, sigma 8.01 m) while the competition flies 100-3000 m at 92 deg.
- No-prior runs (a large map, no prior) are closer to the competition search area: 0.75 / 0.79 against 0.81 / 0.85 with a prior, and retrieval costs 1.4 s/image.

## EO (UAV-VisLoc) baseline

MegaLoc + PCA-VLAD retrieval (1024 m tiles, top-10) -> EDM matching (windows, mask off), `benchmark_data/queries_small.json` (198 queries), leave-one-region-out scored with the old bands (+8 / +4 / +2 / -4): 1328 points (6.71 per query), 167 of 198 under 100 m, 5 wrong, 7 no match, 3.55 s per query (matching only). Settings were chosen on the same queries; run-to-run noise about +/- 10 points.

## Thermal-Oblique (tilted frames, branch oblique-test)

Single frames of ScalLoc's Thermal-Oblique (Changsha, same `ref.tif`; 216 sequences, 28,112 frames, pitch -27..-40, height 150-250 m, 1280 x 1024, 8-bit, no raw16). Frozen test set: 162 frames (18 cells of height x pitch x day/night, one frame per sequence, all >= 150 m apart; 4 other sequences held out for calibration), 5 km prior, thresholds 35/35, same matcher. The camera is gimbal-stabilised, narrow-FOV (35.4 deg) and high-res, over familiar geography: this tests tilt handling, not the competition camera. Intrinsics are ASSUMED (f = 2001.06 px from the ScalLoc config; the CSV has none); yaw = image-up azimuth (offset 0) and pitch = DJI (-90 nadir) were fixed on 10 calibration frames (only that convention matched: 6/10, others 0/10). sigma = 8.0-8.2 m here, so the +10 band is within 8 m.

| Condition | Accuracy | Answered | Wrong | p50 / p95 (m) | Points +10/+6/+3/0/-20 | s/img |
|---|---|---|---|---|---|---|
| oracle crops: a nadir assumption | -0.123 | 10 | 10 | 248 / 319 | 0/0/0/0/10 | 1.8 |
| oracle crops: b rectified, ray position | 0.201 | 77 | 1 | 16.0 / 37.0 | 3/38/29/6/1 | 1.6 |
| oracle crops: c rectified, planar PnP + attitude-consistency gate | 0.342 | 77 | 0 | 8.1 / 27.2 | 38/22/14/3/0 | 1.7 |
| `./run` a | -0.136 | 11 | 11 | 301 / 362 | 0/0/0/0/11 | 16.6 |
| `./run` b | 0.260 | 106 | 1 | 16.7 / 35.3 | 3/45/47/10/1 | 10.2 |
| `./run` c (PnP; identical to a real c run on 10 frames) | 0.459 | 106 | 2 | 7.8 / 31.8 | 54/35/11/4/2 | 10.2 |

- Retrieval recall@5 / @20 (tile holding the true optical-axis ground point): a 0.20 / 0.43, b 0.76 / 0.85.
- Rural 0.61 vs urban 0.30 (run c); day 0.52 vs night 0.39; height 150 / 200 / 250 m: 0.50 / 0.52 / 0.35; pitch 30 / 35 / 40: 0.45 / 0.46 / 0.46. Unanswered frames with oracle crops have 9-34 inliers (urban median 14, rural 18): too little texture overlap, not rejected geometry.
- Focal check (6 accepted calibration frames): the PnP fit prefers f = 2270 px (31.5 deg) but per-frame fits range 1700-2390 and the reprojection error only drops 5.2 -> 4.6 px; rescoring the test set once with 2270 gave oracle c -0.046 (b 0.146), clearly worse, so the assumed f stays.
- One `./run` b frame hit the 28 s deadline; sigma is computed from the assumed intrinsics. Code: `nadir/oblique.py`, `nadir/rectification.py`, `scripts/oblique_*.py`, `scripts/run_oblique.sh`; results in `runs/oblique/` (not tracked).
- The PnP pose is now used only when its attitude is within 15 degrees of the recorded gimbal attitude. The threshold was supported by the held-back calibration frames (successful poses: 1–5 degrees; alternate planar solutions: roughly 90–130 degrees). On the frozen oracle set this rejects the two catastrophic PnP substitutions and retains the ray estimate instead.

## Port of the contest-dataset pipeline fixes (branch oblique-test)
Adaptive scale, coarse_corr (+ host fp16 strip features for big maps), OOM guard, camera-foot / PnP / centre position flag, PnP distortion fix; flags `--scale fixed|adaptive`, `--coarse-corr N`, `--position camera_foot|pnp|centre` (defaults: adaptive, 4, camera_foot; `--scale fixed --coarse-corr 1` reproduces the old behaviour). Official scorer, 28 s deadline, resume and output format unchanged.
- P4 val80 (synthetic thermal from the optical map: geometry only): 0.805, 1 wrong, 97% answered, 4.5 s/image (0.720 / 0.825 / 0.900 / 0.775 for 100-300 / 300-1000 / 1000-2000 / 2000-3000 m); identical to the contest-dataset run.
- Thermal-UAV 800 `./run`: pooled 0.8033 (was 0.8007), 2 wrong (same), 130 no match (was 132), p50 3.0 m, 7.5 s/image mean, max 19.5 s (was 8.3 / 29.0).
- Thermal-Oblique frozen 162: run b unchanged (0.260, 1 wrong); PnP run c 0.489, 0 wrong, p50 7.8 m (was 0.459, 2 wrong) - the difference is the uncommitted attitude gate in the working tree, not the port.

## dev-best (tag dev-best-0.794): ported work + two safety changes
Branch from the ported oblique-test head d46ba2c; oblique-test itself is back at 2b50868 (PnP attitude gate, before the port).
- Dev score: contest-dataset dev set, 500 frames, no prior, defaults only (`map_name` d1): accuracy 0.794, 423 answered, 1 wrong, p50 5.0 / p95 10.9 m, 6.1 s/image (100-150 m 0.744 / 150-250 m 0.775 / 250-350 m 0.891). Offline estimate with gate 0.30: 0.794; gate 0.15: 0.790.
- Settings chosen on dev (same frames they are scored on, so expect lower on unseen data): geometry gate 0.30 scale / 15 deg; two-pass matching; low-altitude matching on the native 0.3 m map; rectification on (`oblique=b`, convention `ps`).
- Changed in a137d9f: (1) the low-altitude rule is a gsd rule: native gsd / 1.5 < 0.5 m takes the native 0.3 m map, whatever the focal length (about 150.18 m at the dev camera, so frames at 150.0-150.19 m now take the 0.3 m path); (2) gate scale tolerance = max(0.30, `gate_relief_m` / altitude), `gate_relief_m` default 0 (no change), and `gate_scale_check=false` turns the scale test off.
- Check: 50 dev frames incl. the 8 at 150.0-150.1 m vs the 0.794 run: the 42 other frames are identical; the 8 boundary frames differ as intended (0.824 -> 0.844 on the 50, 0 wrong). Not a new 500-frame score. A first run under heavy machine load lost 8 frames to the 28 s cap; the rerun on an idle machine did not.
- Tried and not adopted (defaults unchanged): no rectification above 250 m 0.797 vs 0.790 (gain under 0.01); tilt switch (T = 3 / 5 / 8 deg) never beat the 250 m switch.
- Scale excess (match scale / expected scale, 378 correct answers of the 0.794 run): median 1.058 (about 5-6 %, spread 0.045), mostly a constant per flight (a focal or map-scale effect; the DEM altitude explains only part of the variation); no action. Scripts: scale_excess.py, scale_fit.py.
- It is not the cause of the 4-8 m offset above 200 m: that error is perpendicular to the ray offset (along it about 0 m), so scaling the ray offset does not remove it.
- No reliable gain: a constant fitted on half the flights was unstable (0.86 vs 1.08) and lost accuracy on the held-out half; the per-frame correction gave +0.014 at >= 200 m, within noise. Defaults unchanged.
