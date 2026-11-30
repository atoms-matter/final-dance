# Candidate: s1 (research-arch-1103) - NOT a dev-best update

Status 2026-11-04: candidate only. dev-best (tag dev-best-0.8675) is untouched. It becomes dev-best only if s1 passes Thermal-UAV held-out with no new wrong answers AND a storage plan for contest-scale maps is feasible (see "Open").

## What s1 is
dev-best plus, all behind default-off switches (configs/research-s1/*.json):
1. **Value-token retrieval** (`vtok_grid`, `vtok_weight` 2): frozen DINOv2-B (torch.hub facebookresearch/dinov2, Apache-2.0) block-9 raw value tokens stored as one continuous grid (6.96 m cells), the frame's token grid is correlated over it, a tile's score is the correlation peak inside it; added as a 6th member of the weighted RRF (MegaLoc+VLAD x2, CFOG 2 m, CFOG 4 m, structural, value tokens x2). Method ported from branch spider-coarse-finetuning (`scripts/vtok.py`).
2. **Retrieval depth 50** (`retrieval_depth` 50, `fallback_ranks` [6, 50]): ranks beyond 20 are matched only for frames still unanswered, inside the time budget.
3. **verify_accept [20, 5, 1]** ported from best-ship: an unanswered frame is answered by its best CFOG-NCC-verified candidate (port reproduces best-ship's decisions on the same frames, 9/9).
Other default-off switches added for testing: `early_stop_inl`, `hard_negative_gt` (evaluation only), `ambiguity_rho`, `revoke_weak`, `weak_defer`, `second_looks` (ported from best-ship), `weak_veto`.

## Results so far (official scoring; stand-in = our Cartosat-like pan simulation of the d1 flights, 500 frames, no prior)
| stand-in | score | answered | wrong | s/img | hard-negative false accepts (of 167) |
|---|---|---|---|---|---|
| dev-best | .818 | 431 | 0 | 3.7 | 1 |
| + value tokens | .8572 | 451 | 0 | 4.4 | 2 |
| + depth 50 | .8764 | 461 | 0 | 6.1 | |
| **s1** (+ verify_accept) | **.8904** | 468 | 0 | 5.3 | 2 (same two 35-inlier fallback accepts) |
s1 - dev-best = +.072, paired bootstrap 95% CI [+.050, +.096]; gains in all 6 spatial groups of frames (0 to +.18).
Thermal-UAV: value tokens alone gave held-out .8675 -> .9010 (one new wrong answer, ir_0545) and small .779 -> .8770 (no new wrong). The full s1 on held-out / small is running.

## Open
- s1 on held-out and small, fake-Orin (28/3, 28/4 s), the 2 hard-negative false accepts (weak_veto), best-ship's real number (its single-band pan reader bug made two of my runs invalid).
- **Contest-scale storage**: the full token grid is 31.7 MB/km2 (768 fp16 channels per 6.96 m cell): 3.2 GB for the 101 km2 Changsha map, 0.89 GB for the 28 km2 stand-in; a 100 x 100 km map would be ~317 GB. A PCA-k + int8 grid (`scripts/vtok.py compress`) is 1.32 MB/km2 at k=64 (13 GB for 100 x 100 km); its retrieval/score cost is being measured.
- Configs reference grids by path (`PATH/TO/...`); grids are built with `scripts/vtok.py build` and are not committed.
