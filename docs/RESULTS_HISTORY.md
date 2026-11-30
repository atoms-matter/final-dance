# Results history: what gave what

Written 2026-11-12 when the frozen midterm submission (d1 0.8632) was declared the current best. Source documents are archived verbatim in `docs/archive/`. All numbers use the official scorer unless noted; "wrong" = error beyond 8 sigma. Nothing here was re-run when this file was written: every figure is copied from the quoted source.

## 1. Ranking on d1 (organiser dev data, 500 frames, no prior)

| Rank | Candidate | d1 score | Answered / wrong | Status |
|---|---|---|---|---|
| **1 (current best)** | **Frozen midterm submission (full_v + Orin speed-ups), contest-style preprocess, serve path** | **0.8632** | 459 / 1 | submitted; 1.8 s median, 10.1 s max on A100 |
| - | Same pipeline, d1-only preprocess (the report's figure) | 0.877 | | superseded by the contest-style figure |
| - | best-ship `90c1340`, shipped + revoke fix | 0.8750 | 461 / 0 | different engine/preprocess, not the submitted figure |
| - | best-ship shipped `f964e81` (before revoke fix) | 0.8770 | 462 / 0 | control |
| - | best-ship + agreement accept (SP+LightGlue) | 0.8894 | 469 / 0 | not shipped: adds wrong answers on pan (TH2 1 -> 3, Oblique 0 -> 1) |
| - | best-ship + BoQ-DINO reserve slots | 0.8764 | 462 / 0 | default-off, below the +0.02 switch rule |
| - | dev-best-0.8675 | 0.841 | 441 / 0 | older lineage, tuned on d1 |
| - | dev-best-0.841 (before 3 changes) | 0.838 | 439 / 0 | |

The submission's figure is the one that counts; the higher best-ship numbers come from a different preprocess and were not what was submitted.

## 2. Other candidates and what produced their numbers

**dev-best (branch `dev-best`, tags `dev-best-0.794`, `-0.841`, `-0.8675`; 2-3 Nov).** Held-out Thermal-UAV 200: .8525 -> **.8675** (178 answered, 1 wrong); small 200: .7005 -> .779; Cartosat-3 pan stand-in .813 -> .818. Gain came from switching the homography scale test of the geometry gate off (removed no wrong candidate in 900 frames, rejected correct ones) and a single-band reference reader (the old one crashed). Not included: abstention model (7 wrong on held-out), XoFTR (7 of 7 wrong), eRoMa. Details: `archive/BEST_RESULT.dev-best.md`, `archive/EXPERIMENTS.dev-best.md`.

**best-ship (branch `best-ship`, tag `best-ship-0.8806`; 4 Nov).** Shipped engine + REVOKE_WEAK 60. TH .9330 -> .9250, TH2 .8465, P2 .9394 -> .9415 (2 -> 1 wrong), P4 val .8253 -> .8180, P4 test .7463 -> .7510, Oblique .4932, impostor false accepts 43 -> 18, d1 .8770 -> .8750. Pan (Cartosat-like) reference costs -0.02 to -0.05 on the real thermal sets. Details: `archive/BEST_RESULT.best-ship.md`.

**s1 candidate (branch `research-arch-1103`; 4 Nov).** dev-best + value-token retrieval + depth 50 + verify_accept. Stand-in score (500 frames, pan, no prior): dev-best .818 -> +tokens .8572 -> +depth 50 .8764 -> s1 **.8904**, 0 wrong (+.072, 95% CI [+.050, +.096]). Thermal-UAV: tokens alone held-out .8675 -> .9010 (one new wrong), small .779 -> .8770. Never adopted: unsolved contest-scale storage (31.7 MB/km2; ~317 GB for 100 x 100 km), 2 hard-negative false accepts, held-out/small full runs unfinished. Details: `archive/CANDIDATE_S1.md`.

**cartosat-ship / MVP freeze (branch `cartosat-ship`, tags `cartosat-merged-v1`, `mvp-freeze-2026-11-07`).** Merge of best-ship with the Cartosat best config (s250 checkpoint, rank-aware 27/35, gsd_retry, coarse-final early fallback, TensorRT). Verified identical to best-ship on 40 d1 frames; no final score recorded, laptop official run was in progress. Details: `archive/BEST_RESULT.cartosat-ship.md`.

**dev-v1 / ir-bench lineage (this branch).** Thermal-UAV `./run` 800 query-runs: 0.8007 (0.8033 after the port of contest fixes), 2 wrong, 3.0 m median, 7.5 to 8.3 s/image. Thermal-Oblique frozen 162: nadir assumption -0.136, rectified ray 0.260, planar PnP + attitude gate 0.459 -> 0.489. P4 val80 0.805. Details: `archive/BEST_RESULT.dev-v1.md`.

## 3. What gave what (changes and their measured effect)

| Change | Effect | Source |
|---|---|---|
| G flat retriever (RRF of MegaLoc + VLAD, CFOG 2/4 m, structural) over old RRF | replay .730 -> .785 | dev-v1 |
| Centre-window fallback | replay .785 -> .793 | dev-v1 |
| Fallback on ranks 6-20 | .649 -> .730 (old reference) | dev-v1 |
| Homography local-area-scale check instead of det check | det check rejected 10 correct answers | dev-v1 |
| Adaptive scale + coarse_corr + OOM guard port | Thermal-UAV .8007 -> .8033, max time 29.0 -> 19.5 s | dev-v1 |
| Plane rectification (oblique b) | -0.136 -> 0.260 | dev-v1 |
| Planar PnP + 15 degree attitude gate (oblique c) | 0.260 -> 0.489, removes 2 catastrophic substitutions | dev-v1 |
| Geometry-gate scale test off | d1 .838 -> .841, held-out .8525 -> .8675 (with the other kept changes) | dev-best |
| Revoke weak proposals (< 60 inliers) | impostor false accepts 43 -> 18; d1 -0.002 | best-ship |
| Agreement accept (SP+LightGlue) | d1 +0.0144 (RGB) but extra wrong answers on pan | best-ship, not shipped |
| Boresight correction | about +0.038 on d1, camera-specific, off | best-ship, not shipped |
| Value tokens + depth 50 + verify_accept | stand-in .818 -> .8904 | s1, not adopted |
| Orin speed-ups on full_v | 500/500 frames identical to repo_v4; 1.8 s median | midterm submission |

## 4. Recovery

All branches and tags were bundled before cleanup in `~/Desktop/Nadir-worktree-backup-2026-11-10/all-branches.bundle` (verified complete). Deleted refs and their tip commits:

```
90c1340870f32610907d531cb01c947568001ca8 best-ship (kept, see below)
41934b18b9bc9bfdf0bf3280ab906386b116c5b9 cartosat-ship
60998d328b2fdee064e98e3261ca3c235e3c089b dev-best
39faad99fc4cc1379b851cfa2e59d38a10421b32 local-research-1102
1337e54d84049bf1d84bd480589ad095260a0672 local-research-1103
e56cd12d2f34a3a6a616d90e93b5578f205fab10 local-research-1103-nt
df0af8003352016e46142a69c0111d8232d709d0 research-arch-1103
5e9694e62854e91c4f13842503104747b182c702 best-ship-0.8806
ff9a5b2d85453b9e52cc35b0d44b7eaae748ebc1 cartosat-merged-v1
ebbb31b36726040e6d7ee0d2279e3a9910f75cf7 dev-best-0.794
62f1c9fa85dd4dd41a0a5aaaf7e2e25977aa4127 dev-best-0.841
151eba4f1944126afa21f42a67bbd7bdb2c78499 dev-best-0.8675
4679349cd04a6e07c148be734f79651617c893b9 mvp-freeze-2026-11-07
bc69dff334902a46688c54cd94c31c3ab7f0824e pre-cartosat-best-ship
```

Restore one with `git fetch <bundle> <ref>:<ref>`. Branch `best-ship` was kept (not deleted) because it is the nearest lineage of the submitted code; its own BEST_RESULT.md is superseded by this file. Remote branches on GitHub were not touched.
