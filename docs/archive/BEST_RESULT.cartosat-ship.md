> **cartosat-merged-v1 verification (6 Nov 2026, laptop, 40 d1 frames: 30 at 160 m and above, 10 below):** (a) old best-ship `90c1340` vs the merged code, same plain config: identical on all 40 frames (same status, same position to 0.00 m, same inliers); (b) merged code with the Cartosat best config vs the earlier .7982 run, on the 30 frames of 160 m and above: identical (30/30 matched, max position difference 0.00 m). Frames below 150 m were not compared (the native scene was missing, so the low-altitude rule was off). 74 unit tests pass. Rollback tag: `pre-cartosat-best-ship`.

# Best result so far

## Current best (dev-best, tag dev-best-0.8675): numbers of the DEV-BEST branch, merged in from its history (best-ship numbers are in the other sections)

## (dev-best section): dev-best-0.841 + three kept changes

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

## Current best (branch best-ship): shipped engine + revoke fix

`nadir/ir_default.py` REVOKE_WEAK = 60: when the final decision is no_match but a proposal with fewer than 60 inliers was emitted earlier (an ambiguity found later), the proposal is revoked; the deadline runner used to keep it (25 of 43 impostor false accepts). Everything else is the shipped engine (f964e81). All numbers: official scorer, end to end, accuracy = points / (10 x frames), one run per set.

| Set | shipped f964e81 | + revoke (this branch) | wrong / false accepts |
|---|---|---|---|
| Thermal-UAV held-out (TH) | 0.9330 | 0.9250 | 0 -> 0 |
| Thermal-UAV small (TH2, incl. night) | 0.8465 | 0.8465 | 0 -> 0 |
| P2 (937 frames) | 0.9394 | 0.9415 | 2 -> 1 |
| P4 val (heights 100-3000 m) | 0.8253 | 0.8180 | 0 -> 0 |
| P4 test | 0.7463 | 0.7510 | 1 -> 0 |
| Oblique | 0.4932 | 0.4932 | 1 -> 1 |
| Impostors (queries with no true tile) | -0.1527 | +0.0140 | 43 -> 18 false accepts |
| d1 (report only, no prior) | 0.8770 | 0.8750 | 0 -> 0 |

Cartosat-3-like panchromatic reference (1 band, 11-bit, 0.28 m, simulated), same engine with the revoke fix: TH 0.880, TH2 0.824, P2 0.937, P4 val 0.8007, P4 test 0.7517, Oblique 0.4914, d1 (report only) 0.8392; impostor false accepts 26 (48 without the fix). The pan cost against RGB is -0.02 to -0.05 on the real thermal sets and comes from the accept gates (new look-alike wrong answers, weak true matches rejected), not from retrieval.

Not shipped (tested; fail the switch rule or add wrong answers): SP+LightGlue agreement accept (d1 0.889 on RGB, but TH2 1 -> 3 wrong on pan), BoQ-DINO reserve slots (TH +0.010, TH2 +0.012, below +0.02; default-off), DINOv3 peak-sharpness veto (default-off), tilt gate, gsd_retry + dense_windows, crop_rule, tta_scales.

Caveats: P4 precision is limited by the generator's injected boresight; Oblique and the impostor set are constructed; d1 is report-only; per-set changes against the shipped engine are within about +-0.01 except the impostor set.

### d1 (real contest-like camera, flights 1-11, 500 frames, no prior; report only, never used to select)

| Variant | accuracy | answered | wrong | note |
|---|---|---|---|---|
| dev-best (older lineage, tuned on d1) | 0.841 | 441 | 0 | figure from its last commit message |
| shipped f964e81 | 0.8770 | 462 | 0 | control before the revoke fix |
| **this branch: shipped + revoke** | **0.8750** | 461 | 0 | -0.002: one answer revoked (its weak proposal had < 60 inliers) |
| + BoQ-DINO reserve slots (variant A) | 0.8764 | 462 | 0 | +0.0014, default-off |
| + revoke + agreement accept (SP+LightGlue weak-match check) | **0.8894** | 469 | 0 | +72 points from 8 rescued frames, -10 from 1 revoked frame; **not shipped**: on the pan reference the same stage adds wrong answers (TH2 1 -> 3, Oblique 0 -> 1) |
| fixed boresight correction fitted leave-one-flight-out | about +0.038 | | 0 new | camera-mount bias of the d1 camera (about 0.6 / 0.9 deg); off until the organisers confirm the contest uses d1's camera and mount |
| pan (Cartosat-like) reference, shipped + revoke | 0.8392 | | 2 | pan cost -0.036 [-0.068, -0.002] |
| pan reference, revoke + agreement accept | 0.8572 | | | the agreement stage helps d1 on pan (+0.018) but hurts TH2 |

The 0.889 figure is the RGB d1 score of the agreement package. It is higher than 0.875, but it is a d1-only gain that does not transfer to the pan reference on the other families, so the best branch keeps 0.875. d1's unanswered frames are mostly flights 10-11 (100-150 m): 15 with the right tile retrieved at 15-34 inliers, 7 under 15 inliers, 8 retrieval misses.

## Full pipeline explanation

One query frame in, one position out (or no match), at most 30 s per frame (`QUERY_TIMEOUT_S`, the deadline runner enforces the budget). Reference = a georeferenced satellite map; with a prior (5 km radius) only tiles inside it are candidates, without one every tile of the map is. Constants are in `nadir/ir_default.py`; the per-set run configs (weak_defer, ambiguity_rho, second looks, extra retrieval members) override it.

### 1. Whole pipeline

```mermaid
flowchart TD
    Q[Query frame + metadata: height AGL, yaw/pitch/roll, camera] --> PRE[Preprocess: undistort, rectify attitude, adaptive scale]
    MAP[Reference map: tiles 256 m + descriptors, built offline] --> RET
    PRE --> RET[Retrieval: weighted RRF of descriptor + structure rankers -> top-20 tiles]
    RET --> T5[Stage top5: match ranks 1-5, 600 m crops, MINIMA-LoFTR]
    T5 -->|inliers >= 35 and gates ok| ACC[Accept candidate]
    T5 -->|10-34 inliers| TP[Two-pass: tighter crop around the predicted footprint]
    TP -->|>= 35| ACC
    T5 -->|nothing| SL[Second looks: map:g0.7, map:inv]
    TP -->|nothing| SL
    SL -->|>= 35| ACC
    SL -->|nothing| FB[Fallback: ranks 6-20]
    FB -->|>= 35| ACC
    FB -->|nothing| CT[Centre stage: ranks 1-20, one centred window each]
    CT -->|>= 35| ACC
    CT -->|nothing| VA[Verify accept: >= 20 inliers and CFOG z >= 5]
    VA -->|verified| ACC
    VA -->|none| NM[No match]
    ACC --> AMB{Ambiguity: rival tile > 600 m away with >= 0.7 x inliers?}
    AMB -->|yes| NM
    AMB -->|no| POS[Position = optical-axis ground point minus camera ray offset]
    POS --> OUT[Answer: lat, lon]
    NM --> REV{Revoke: earlier proposal < 60 inliers?}
    REV -->|yes| DEL[Proposal deleted, answer = no match]
    REV -->|no| KEEP[Earlier strong proposal kept]
```

### 2. Preprocessing (per frame)

```mermaid
flowchart LR
    A[Raw frame 16-bit] --> B[Lens undistortion from the camera model]
    B --> C{Tilted frame?}
    C -->|pitch or roll off nadir| D[Rectify with yaw, pitch, roll: PS body-attitude convention, image up = yaw + 180]
    C -->|nadir| E
    D --> E[Adaptive scale]
    E --> F[Matching gsd = native gsd / 1.5, clipped to 0.5 .. 8 m per px]
    F --> G[Retrieval gsd = native gsd clipped to 1 .. 8 m per px]
    G --> H[Query ready: rectified image, gsd, ray offset]
```

Native gsd = height AGL / focal length in pixels. Footprints of 200-300 m stay at 0.5 m/px; high altitude frames are matched at coarser gsd so their footprint fits a 640 x 480 window. Frames whose native gsd / 1.5 is below 0.5 m/px (height under about 150 m for the d1 camera) are matched on a finer 0.3 m map read by window from the satellite file (`LOW_GSD_FINE`).

### 3. Retrieval (offline index + online ranking)

```mermaid
flowchart TD
    subgraph Offline
      M1[Reference map] --> TI[256 m tiles]
      TI --> D1[Descriptors: MegaLoc, VLAD 11, VLAD 8, BoQ-DINOv2, BoQ-ResNet50]
      TI --> D2[Structure maps: CFOG 2 m, CFOG 4 m, gradient structure]
    end
    subgraph Online
      Q1[Query] --> E1[Query descriptors, central 400 m window]
      Q1 --> E2[Query CFOG and structure maps]
      E1 --> S1[DESC score per tile = z-sum of the five descriptor similarities]
      E2 --> S2[CFOG 2 m, CFOG 4 m, STRUCT correlation per tile]
      S1 --> RRF[Weighted RRF, k = 60: DESC weight 2, CFOG2, CFOG4, STRUCT weight 1]
      S2 --> RRF
      RRF --> TOP[Top-20 tiles; optional 5 km prior removes tiles outside it]
    end
    D1 --> S1
    D2 --> S2
```

Known weakness: at night CFOG / structure recall at 20 falls from 0.86 (day) to 0.47 while BoQ-DINOv2 holds (0.86 / 0.82), and the fusion drowns it; the default-off `reserve` option (guaranteed BoQ-DINO tiles) addresses that. On the pan reference, retrieval recall at 20 is the same as on RGB: the pan loss is in the accept stage, not here.

### 4. Matching one candidate tile

```mermaid
flowchart LR
    T[Candidate tile] --> C[Cut 600 m crop from the reference at the matching gsd]
    C --> W[Slide 640 x 480 windows over the crop]
    W --> L[MINIMA-LoFTR fp16 on each window: query vs map window]
    L --> R[RANSAC homography, 3 px threshold, inliers counted]
    R --> X{60 inliers in one window?}
    X -->|yes| E[Early exit, candidate done]
    X -->|no| N[Next window]
    N --> L
    E --> G[Gates: homography_ok, scale within +-30 %, rotation within +-15 deg]
    G --> I[Candidate inliers + homography + footprint]
```

`homography_ok`: local area scale at the query centre in 0.2 - 5, no flip, convex footprint, centre inside the tile. A candidate is accepted at 35 inliers. A top-5 accept below `weak_defer` (60) inliers does not end the search: the fallback stages still run and a later candidate replaces it if it has at least 1.5 x its inliers.

### 5. Accept and abstain logic (where false answers are stopped)

```mermaid
flowchart TD
    P[Best candidate after all stages] --> A{Inliers >= 35 and gates ok?}
    A -->|no| V{Verify: >= 20 inliers, CFOG z >= 5, >= 1 above any tile 600 m away}
    V -->|no| NM1[No match]
    V -->|yes| AM
    A -->|yes| AM{Ambiguity: a tile > 600 m away with >= 0.7 x the inliers?}
    AM -->|yes| NM2[No match: refuse the answer]
    AM -->|no| OK[Answer]
    NM1 --> RV
    NM2 --> RV{Final result is no match, but an earlier proposal had < 60 inliers?}
    RV -->|yes| REV[Revoke: delete the proposal]
    RV -->|no| ST[Keep the earlier strong proposal]
```

The revoke step is the change on this branch. The engine emits a first proposal as soon as a candidate reaches 35 inliers, to meet the deadline. If an ambiguity found later turns the final decision into no match, the old runner still kept that first proposal. Now the engine remembers the last proposal's inliers and, when the final result is no match and that proposal had fewer than 60 inliers, tells the runner to write no match. A strong proposal (60 inliers or more) is never revoked. Effect: impostor false accepts 43 -> 18, no new wrong answer on any scored set. The remaining 18 false accepts look like weak true matches and none of the logged signals separates them.

### 6. Position output and scoring

```mermaid
flowchart LR
    H[Accepted homography, tile geo-transform] --> G[Ground point under the image centre]
    G --> O[Minus camera ray offset from yaw, pitch, roll and height AGL]
    O --> U[UAV position lat, lon]
    U --> S[Official score per frame]
    S --> T[Error vs sigma: <= 1 sigma +10, 2 sigma +6, 4 sigma +3, 8 sigma 0, beyond 8 sigma -20, no match 0]
```

Accuracy = total points / (10 x frames). A wrong answer costs 20 points, which is why the switch rule demands zero new wrong answers and zero new false accepts.

### 7. Which options are on, off, or rejected

| Option | state | evidence |
|---|---|---|
| attitude rectification (`OBLIQUE = b`, PS convention) | on | shipped |
| adaptive scale, low-gsd fine map, two-pass, verify accept, weak defer, ambiguity rho, second looks | on (per-set configs) | shipped |
| revoke weak (`REVOKE_WEAK = 60`) | **on, this branch** | IMP false accepts 43 -> 18, 0 new wrong, transfers to pan (48 -> 26) |
| BoQ-DINO reserve slots | off | TH +0.010, TH2 +0.012, P2 +0.0025: below the +0.02 rule |
| DINOv3 correlation peak-sharpness veto | off | removes 7 of 18 impostors but loses 3 TH2 answers |
| tilt gate (SP+LightGlue on tilted frames) | off | Oblique +0.118, synthetic tilted P4 -0.0075 |
| boresight correction | off | d1 +0.038 leave-one-flight-out, camera-specific |
| agreement accept (SP+LightGlue weak-match check) | rejected | d1 0.889, but adds wrong answers on pan |
| gsd_retry, dense_windows, crop_rule, tta_scales, no scale gate | rejected | d1-only gains, extra impostor false accepts or wrong answers |
| SP+LightGlue as main matcher, RoMa, XoFTR, DINOv3 dense, LightGlue fine-tunes | rejected | do not beat LoFTR end to end |

### 8. Known limits

- Pan reference (Cartosat-3-like, 0.28 m, 11-bit) costs -0.02 to -0.05 on the real thermal sets, from new look-alike wrong answers and weak true matches rejected by the gates (verify z falls under 5 on pan).
- Orin NX 16 GB: the shipped engine needs about 12.5 GB on a TH2-size map and its p95 latency is 20-35 s on an A100 against the 30 s budget; contest-scale tile descriptors would be about 95 GB in fp32 (48 GB in fp16, which loses no recall). Not yet measured on real hardware.
- Without a prior the median time per frame doubles (4.2 -> 8.6 s on the A100).
- All thresholds were chosen on the dev sets; d1 is report-only.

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

## MVP freeze (2026-11-07): the frozen stack, its numbers, and what is still running
**Stack (everything default-off in the code; this is a config):** merged retrieval ensemble of final500 (MegaLoc + VLAD + CFOG + structural + value tokens + BoQ, weighted RRF) -> MINIMA-LoFTR fp16 with the **s250** checkpoint (a coarse-transformer-only fine-tune; selected on a Changsha validation set by a rule fixed in advance, no d1 / Cartosat data in its training, labels or selection; referenced by path and sha256 `ea5c4b05...` (full prefix `ea5c4b0541d8d364`), not committed; loaded via `NADIR_MINIMA_CKPT` in `scripts/match_minima.py`, every run logs `MATCHER_CKPT <path> sha256 <prefix>`; the backbone tensors are bit-identical to stock, so the TensorRT backbone plan stays valid) + **rank-aware accept: 27 inliers in the top-5 stages (incl. gsd_retry and the two-pass re-match), 35 at fallback ranks 6+ and the centre stage** + `gsd_retry [1.5]` + **coarse-final early fallback** (`coarse_fallback`: run right after retrieval for frames below 150 m, used only if the frame ends unanswered, at z >= 5.56) + TensorRT backbone. **DEM height (`dem_height`, Copernicus GLO-30, per-candidate height above ground) is code, OFF by default**; its inclusion is decided by the official runs (rule recorded in `cartosat/WORK_LOG.md`). Frozen config: `container/config/mvp.json` (template, `@REF@` placeholders). Nothing here commits weights, maps, stores, TensorRT plans, organiser images or per-frame results.

**Numbers, with what they are (all on the 500 d1 dev frames, which also influenced settings, so none is an out-of-sample estimate):**
| quote | set | status |
|---|---|---|
| PARAM integrated, as reported by the PARAM session (not reproduced on the laptop): A2 .8352, B2 .9193 | A2 / B2 | IN-SAMPLE for the thresholds: T = 27 was re-picked on HN120 (60/60 protocol), and the 27 / 35 split was proposed after the LOW run at T = 27 had been seen; the checkpoint itself is out-of-sample |
| laptop final500 .7982 (stock matcher, gsd_retry) | 500 | gsd_retry picked on A, confirmed on B |
| laptop rank500 .8128 (s250 + 27/35, laptop, 500) | 500 | in-sample for 27 / 35 as above |
| laptop cfe500 .8862 (gate 5.1) / .8742 (gate 5.6, replay) | 500 | in-sample: the gate was chosen on dev frames (5.1 on A + 60 HN, 5.6 from a truth-masked test over all 500) |

**Official laptop run: in progress.** 500 frames as 5 balanced blocks of 100 with DEM off and on interleaved (so the laptop's changing speed hits both alike) plus HN120 for each, every run logging power profile, governor and GPU clock/throttle flags. Results, the DEM decision and the per-half / per-band / by-source table will follow in `RESULTS_FREEZE.md`. Phase 1 audit: `cartosat/AUDIT.md` (PASS 1-5, 8; UNSURE 6 network, 7 SPEC; FAIL 9 traceability, 10 container licences, 11 anonymity: fixes proposed, not applied).
