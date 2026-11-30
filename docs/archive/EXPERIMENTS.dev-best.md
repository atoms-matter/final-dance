# Experiments since dev-best-0.841

Format of every cell: score / answered / wrong (official scoring, `nadir/scoring.py`). "-" = not run. Sets: **held-out** = Thermal-UAV held-out 200 (5 km prior); **small** = Thermal-UAV small 200 (5 km prior); **d1** = organiser dev set, 500 frames, no prior, colour (Pleiades RGB) map; **stand-in** = d1 frames on a Cartosat-3-like reference (`scripts/make_cs_standin.py`: single panchromatic band 0.45-0.90 um built from the Pleiades bands, 11-bit, 0.3 m, fine map on; "sharp" unless noted). Laptop RTX 4060, s/image is a noisy mean.

## Pipeline as it is now

1. **Preprocess.** Raw16 frame -> 8 bit by a 1-99 percentile stretch. Scale from the native intrinsics and `height_agl_m`: matching gsd = native gsd / 1.5 clipped to [0.5, 8] m/px; frames whose native gsd / 1.5 is under 0.5 m (about < 150 m at f = 200) match at the native gsd with floor 0.3 m on the 0.3 m fine map, read by window from the satellite tif (`fine_map_src`, stretched on the fly; a single-band tif is read as grey x3). Retrieval gsd = native gsd clipped to [1, 8].
2. **Rectify.** `oblique = b`, convention `ps`: the frame is rectified with yaw / pitch / roll (image up = yaw + 180) onto a north-up grid.
3. **Retrieval.** Weighted RRF (k = 60) of MegaLoc + shared-VLAD descriptors (query descriptor window 400 m), CFOG 2 m, CFOG 4 m and the structural gradient ranker over 256 m tiles (50 % overlap); top-20; 5 km prior or the whole map.
4. **Matching.** Top-5 tiles as crops at the matching gsd (`crop_rule tile_footprint`: never larger than 600 m / tile + query footprint); MINIMA-LoFTR fp16 on 640 x 480 windows, early exit at 60 inliers; the CNN backbone as a batch-1 TensorRT engine with the query-feature cache (`trt_backbone`, engine built per GPU).
5. **Gate.** `homography_ok` (local area scale 0.2-5, no flip, convex, centre inside the tile) and rotation within 15 deg; the homography **scale** test is off (`gate_scale_check false`).
6. **Accept / fallback.** Answer at >= 35 inliers. Near misses (10-34) get a two-pass re-match on a tight crop (1.5 x footprint). Still unanswered: ranks 6-20, then a centred-window pass on ranks 1-20. Optional (off) before those: `gsd_retry`, `dense_windows`. One 28 s budget per image; a stalled candidate counts at most 8 s.
7. **Position.** Ground point under the image centre minus the camera ray offset (attitude, height AGL). Optional (off) `boresight_k`.

Current best config = defaults + `{"crop_rule": "tile_footprint", "trt_backbone": "<plan built on this GPU>"}`.

## All experiments

| idea | what changed | held-out | small | d1 | stand-in | verdict |
|---|---|---|---|---|---|---|
| baseline dev-best | a660650 + tile_footprint + TRT cache | .8525 / 175 / 1 | .7005 / 154 / 3 | .838 / 439 / 0 | .813 / 428 / 0 | reference |
| **scale gate off** | `gate_scale_check false` | **.8675 / 178 / 1** | **.779 / 166 / 2** | .841 / 441 / 0 | .818 / 431 / 0 (soft .806 / 427 / 0) | **kept (default)**: removed no wrong candidate in 900 frames, cost correct ones (H scale 1.3-1.5 on a few UAV frames); contest heights are above take-off so terrain moves the scale |
| rotation gate off too | `geom_gate null` | - | .794 / 166 / 1 | .841 / 441 / 0 | - | option only: rotation test unproven at the final yaw noise |
| single-band map reader | `band_indexes` / `StretchedSatMap` read [1,1,1] for one band | - | - | - | needed (the old reader crashed) | **kept (default)**: robustness, no score change |
| 8 s cap on candidate time | (already in a660650) | - | - | - | - | bug fix, kept |
| gsd_retry [1.5] | top-5 again at a 1.5x coarser gsd, unanswered frames only | .8675 / 178 / 1 | .779 / 166 / 2 | .853 / 447 / 0 | .827 / 436 / 0 (soft .818 / 433 / 0) | **off by default**: neutral on both held-out sets, +0.009..0.012 on d1-type data; old degraded ref .700 -> .741 |
| dense_windows 2.0 | top-5 again with 2x windows per axis | .8675 / 178 / 1 | .779 / 166 / 2 | - | .825 / 434 / 0 | **off by default**, same profile |
| retry + dense | both | .8675 / 178 / 1 | .779 / 166 / 2 | - | .830 / 437 / 0 | off by default; the gains overlap |
| boresight_k [0.0127, -0.0185] | subtract k x height in the image-up frame | n/a (other airframe) | n/a | .838 -> .877 / 439 / 0 in-sample; leave-cluster-out .868-.869 | .871 / 437 / 0 (with retry + dense; in-sample) | **off by default**, fitted on d1: airframe / mount specific, calibrate on the organisers' dev GT first |
| co-registration to Sentinel-2 | `scripts/coregister_s2.py` (10 m gradient-magnitude NCC, tiles x scenes, median, refuses on low peak / spread) | - | - | - | injected shifts of 12 / 25 m recovered to ~1 m; unshifted map within 1-3 m of S2 | **tool**: untested on a real Cartosat map |
| RoMa rescue (laptop harness) | MINIMA-RoMa on ranks 1-10 of the unanswered frames | 3 of 25 rescued, 0 wrong, 67 s / frame | - | - | - | killed: too slow |
| multi-scale query TTA | top-5 at query scales 0.8 / 1.25 for unanswered frames | .8675 / 178 / 1 | .7655 / 166 / 3 | .852 / 447 / 0 (7 of 61 rescued) | - | killed: d1-only gain, 1 more wrong on small |
| planar-PnP position | PnP instead of the ray position | - | - | .342 vs .548 (280 frames) | - | killed |
| confidence signals | inlier spread, 4x4 coverage, match confidence, texture, scale deviation vs inlier count (AUROC 25-55 inliers) | inl .83, scale dev .83 | inl .79, scale dev .51 | inl .82, coverage .82 | - | killed: nothing beats the inlier count consistently |
| lower accept threshold 27-30 | emulated on top-5 candidates | +.01..0.015, wrong at 25 | +.002..0.008, +1 wrong at 27 | +.03, +1 wrong at 25 | - | killed |
| fallback / centre accept 40 | emulated | -.005 | -.01 | -.016 | -.011 on degraded | killed |
| CLAHE / local normalisation / gradient / polarity input (retry on unanswered frames) | preprocessing of query and crop | CLAHE 1 accepted, wrong; LCN 0; grad 1 accepted, wrong; inv 0 | grad 0, LCN 0, inv 0 | - | CLAHE 1 / 0 wrong; LCN 6 (1 wrong); grad 12 (1 wrong); inv 5 (0 wrong) | killed (new wrong answers); inv neutral |
| global coarser matching gsd | `adaptive_match_div` 1.0 / 0.7 | n/a (UAV at the floor) | n/a | .824 / 436 / 0 (clean) | blur-only ref .688 -> .758 (1.0), .423 (0.7) | killed as a global setting |
| reference degradations (d1, fine map off, one factor) | unchanged .785 / 421 / 2; 1 m .768 / 411 / 1; gamma .770 / 417 / 4; grey .783 / 421 / 2; **blur 1.5 px .688 / 379 / 4**; all together .700 / 383 / 4 | - | - | see cells | - | blur is the factor that hurts; the all-in 1 m + blur stand-in was too pessimistic |
| forward-backward check, voting, MIND, texture window skipping, ambiguity score, DINOv3 | - | - | - | - | - | not run |

### Teammate branch (best-e2e-pipeline-notta, 1a6d365) merged with ours (local-research-1103-nt)

Abstention model (expected points, fitted on 313 d1 frames), eRoMa and XoFTR rescue tiers, full-LoFTR TensorRT engine. Their engine and our cached-backbone engine are exclusive.

| config | held-out | small | d1 | stand-in | verdict |
|---|---|---|---|---|---|
| theirs as published (A) | .815 / 186 / 7 | - | .830 / 456 / 6 | .768 / 440 / 9 | not adopted |
| + scale gate off + tile_footprint (B1) | - | - | - | .841 / 457 / 4 | better on the stand-in, still fitted on d1 |
| B1 with our cached-backbone engine (B2) | - | - | - | .825 / 460 / 8 (2.2 s vs 2.8 s) | the model is tied to its engine's match statistics |
| B1 without XoFTR (E) | .804 / 184 / 7 | .743 / 168 / 5 | - | .845 / 453 / 2 | XoFTR removal helps the stand-in; the model still floods wrong answers on held-out |
| E with the cached engine (E2) | .819 / 181 / 5 | - | - | .833 / 458 / 6 (2.1 s) | faster, 4 more wrong than E on the stand-in: the model is tied to its engine |
| plain 35 gate + their LoFTR engine (D0) | - | - | - | .800 / 426 / 1 | - |
| D0 + eRoMa + XoFTR (D1) | .800 / 186 / 8 | .683 / 179 / 13 | - | .806 / 436 / 3 | XoFTR accepts at 7 / 10 inliers: 7 of 7 held-out answers wrong |
| eRoMa tier alone | no own held-out run | - | - | 6 right, 0 wrong in D1 | not adopted until it has one |

Not taken from their branch: the abstention model (7 wrong on held-out, fitted on d1, training code outside the repo), XoFTR, eRoMa (no held-out run of its own).

### Map-shift table (whole map displaced; answers displaced in 8 directions, averaged; stand-in sharp)

| shift | 100-150 m | 150-250 m | 250-350 m | all |
|---|---|---|---|---|
| 0 m | .792 | .768 | .884 | .818 |
| 3 m | .782 | .757 | .819 | .791 |
| 5 m | .747 | .729 | .780 | .755 |
| 10 m | .536 | .587 | .694 | .592 |
| 15 m | .402 | .445 | .526 | .446 |
| 25 m | .238 | .269 | .333 | .272 |

## How much is tuned to d1

- **Held-out (Thermal-UAV, different camera and map):** only the scale-gate result (+0.015 / +0.078) and the neutral results of retry, dense windows and their combination, plus the whole teammate comparison (their abstention model and XoFTR thresholds fail here).
- **d1 / stand-in only (same area and flights as the dev map):** boresight constants, every "d1 gain" of retry / dense / TTA, the preprocessing retries, the degradation and map-shift tables, the loss breakdown. The stand-in is built from the d1 satellite, so it is not a separate region; its pan band weights (NIR share) and the 0.6 px soft blur are assumptions.
- **Inherited from dev-best and chosen on d1:** the rotation gate (15 deg), the low-altitude rule (native gsd, floor 0.3 m), the two-pass margin. The accept threshold 35 was chosen on the 800 Thermal-UAV query-runs.
- **Developed only below 350 m:** nothing here is validated at 1000-3000 m.
