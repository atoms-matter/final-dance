# Fine matcher: what we know, where we lose, what to do next (updated 14 Nov 2026, 13:30)

Evidence: FINETUNE_ROUNDS.md (rounds 1-11). Code: `ft_code/` (cluster `/scratch/yashm.iitp/hif_fine_v1/ft_code/`). No d1 / Cartosat data in any training or choice.

## 1. Current best (full pipeline, repo_bench, one batch, same code)

| | d1 truth | d1 5 km | HyTES held-out | YoloCA+Canyon | tuav_test | mean 5 | P4 | wrong metadata d1 / HyTES / YoloCA |
|---|---|---|---|---|---|---|---|---|
| production | 0.869 | 0.877 | 0.606 | 0.926 | 0.917 | 0.839 | **0.764** | 0.722 / 0.308 / 0.628 |
| **s250 brute force** | 0.900 | 0.913 | **0.674** | **0.931** | **0.938** | **0.871** | 0.744 | 0.775 / **0.417** / **0.654** |
| L brute force | **0.920** | **0.921** | 0.659 | 0.869 | 0.930 | 0.860 | 0.737 | **0.785** / 0.406 / 0.586 |

Brute force = layer-8 features, every mutual nearest neighbour (LoFTR cut-off 0), no fine stage, RANSAC 8 px, inlier settings scaled by the validation impostor ceiling.
Both brute-force weights answer the same number of frames at top-5 (d1 438 / 436 vs production 374) at the same speed (5.7 s vs 7.2 s); the speed gain is brute force, not L.

## 2. Where the points are lost (measured)

| Loss | Size | Where | Root cause |
|---|---|---|---|
| Confident wrong answers (-20) | tuav_test 15 (s250-bf) vs 3 (production); P4 6 vs 1; HyTES 6 | repetitive ground, ~300 m | brute force answers frames production gives up on; look-alike crops out-match the truth crop. Cascade / veto / agreement do not separate them (rounds 9, 11) |
| d1 positions in the +6 band | ~0.3 pts/frame | d1 only | d1 aircraft: ~1.2 deg sideways camera angle, height ~6 % above metadata (calibration, not matcher) |
| HyTES high altitude | 0.67 | 1000-3000 m | truth itself has per-line offsets (lat_gtruth uncorrected); NAIP/S2 resolution; few training frames 1500-2000 m |
| Fine-tuning does not generalise | L/R11 vs s250 | every set except HyTES | training on HyTES raises the inliers of WRONG placements as much as of right ones; the accept bar must rise with it, the gain vanishes; the training loss (dual-softmax focal) is not what brute force uses |

What does NOT help (tested): sub-cell positions, ratio test, MAGSAC, dense correlation (yaw x scale x translation), inliers x hull, rotation/scale vetoes, low-altitude threshold (pipeline),
cascade production -> brute force, two-matcher agreement, near-shift negatives (pair level yes, oracle / pipeline no), all-near-shift negatives, stock init + near-shift, RoMa.

## 3. Directions, ranked by expected gain / cost

**A. The accept decision across candidates (biggest lever: the -20s).** Every test so far looked at ONE candidate (its inliers, hull, geometry). The aliasing signature is relational:
the best candidate vs the best candidate at a DIFFERENT place (second-best margin), agreement between stages / gsd retries, the coarse retrieval score of the crop, height / scale consistency,
spatial spread of inliers. Plan: (1) run the pipeline with every candidate logged (log_shadow) on non-d1 flights (HyTES train flights must first be made into eval sets; tuav/bench are spent for choice),
(2) fit a small classifier right vs wrong on candidate-set features, (3) choose its threshold on held-out flights, (4) pipeline. Round 3's negative result was single-pair only.

**B. Training objective aligned with brute force.** Brute force decides by mutual nearest neighbours of L2-normalised layer-8 features + RANSAC count. Train exactly that: InfoNCE on cosine
similarity of true cells (row and column), plus an absolute margin (impostor cells below m, true cells above m) so a cosine floor becomes a usable reject signal. Round 12 tests first whether
a cosine floor separates anything on today's weights (pair level, running).

**C. Data (needs a go).** Rebuild from hif_merged 94.5 k + 6.7 k source frames at 100-300 m: NAIP everywhere, Sentinel-2 only >= 6.7 m/px at low weight; labels by agreement of stock LoFTR,
RoMa and CFOG; per-line offsets re-audited so HyTES truth is clean; validation per altitude band with near-shift and retrieval-mined impostors. The 150-500 m thermal band
(where tuav_test / YoloCA alias) is thin today.

**D. Architecture (after A-C).** (1) Matching at 1/4 instead of 1/8 for precision at low height (costly); (2) a learned consistency head that votes displacements of mutual NNs
(translation + small yaw / scale) - the hand-made version (dense correlation) lost, a learned one is untested; (3) train the backbone's last stage (frozen in every run so far).

**E. d1 calibration (team decision).** Mount angle ~1.2 deg (held-out within 1 sigma 0.84 -> 0.92) and height scale ~1.06 (+0.013 accuracy). Fair only if the hidden test flies the d1 aircraft.

## 4. Queue (2 GPUs)

| job | what | status |
|---|---|---|
| 808033 | s250-bf accept settings x1.15 / x1.30 / x0.85, all sets + P4 (choice on HyTES held-out) | running |
| r12 (inside 808033) | cosine floor + s250/L similarity ensemble, pair level | running |
| 808037 | s250-bf with the similarity position fit, all sets + P4 | queued |
| next | B (bf-aligned training) if the cosine floor separates; A data collection (log_shadow pipeline runs on non-d1 flights) | to queue |
