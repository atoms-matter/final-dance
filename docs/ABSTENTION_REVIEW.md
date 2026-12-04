# Abstention review of the submission config (5 Dec 2026)

Scope: every step that decides **answer or refuse** in `configs/the_chosen_one_w.json` (the default of `./run`), on `main` at `ef9ce20`. For each: what it does, what is wrong or weak, and what to do. Code paths are under `current_best/engine/`.

Every fix below is a switch, off by default in the code. On 5 Dec the submission config turned on `verify_gate_only`, `verify_far_pos`, `verify_pool 16`, `verify_two_pass` and `veto_drops_coarse` (not `veto_verify`). **These change answers and have not been run on data.** The config as it was before is the arm `tcw_baseline`, for a paired run.

## Verdict

| # | Step | Verdict | Action |
|---|---|---|---|
| 1 | Flat-photo guard | keep | none |
| 2 | Last-answer rule (coarse match) | **hole** | `veto_drops_coarse`: on |
| 3 | `homography_ok` | keep | none |
| 4 | Geometry gate | weaker than documented | test the scale check before changing |
| 5 | Inlier bars | keep | none |
| 6 | Two-pass | keep | none |
| 7 | Check before each proposal is sent | keep, known risk | none |
| 8 | Final ambiguity veto | keep | sweep rho later, not on d1/dev2 |
| 9 | Verify-accept: gate | **hole** | `verify_gate_only`: on |
| 10 | Verify-accept: veto | **hole** | `veto_verify`: built, off |
| 10b | Verify-accept: far rivals by tile centre | **weak** | `verify_far_pos`: on |
| 10c | Verify-accept: rivals only in the top 8 | **weak** | `verify_pool 16`: on |
| 10d | Verify-accept: two-pass never verified | **gap** | `verify_two_pass`: on |
| 11 | Withdrawing a sent proposal | keep | test `revoke_weak 60` |
| 12 | Position solve checks | correct, never refuse | consider refusing extreme scale |
| 13 | 86-version search | done: off since `26718ba` | none |

## Coarse stage

### 1. Flat-photo guard
- **What:** blocks the coarse match when under 92.6 % of the image has detail (`flat_tau 4.13`, `flat_min_frac 0.926`).
- **Weak:** it guards only the coarse answer; fine answers have their own checks, so that is fine.
- **Do:** keep.

### 2. Last-answer rule
- **What:** a coarse-only match at Q1 slot 1 (the DINO sweep's best spot) when the sweep's z is at least 6.1 and the guard passes. A fine answer replaces it; otherwise it stands.
- **Hole:** when the fine stage **refuses its answer as ambiguous** (a strong match more than 8σ away), the coarse match still stands (`nadirx/pipeline.py`: `final = coarse_dec` unless fine matched). The veto has just found two strong places on repeating terrain, and the coarse rule answers one of them anyway.
- **Fix:** `veto_drops_coarse` (top-level key). When the fine debug carries `ambiguous_far`, the coarse match becomes `no_match` (`why: veto_coarse`). It can only remove answers. Check: `tests/check_veto_drops_coarse.py`.

## Fine stage

### 3. `homography_ok`
- **What:** finite H, local area scale 0.2 to 5, convex footprint in front of the camera, centre inside the crop.
- **Do:** keep; it only removes broken fits.

### 4. Geometry gate
- **What the docs say:** scale within ±30 %, rotation at most 15°.
- **What ships:** `gate_scale_check` is **false** (`mvp.json`), so there is **no scale test**. And `rot_override [100, 30]` lets any candidate with 100 or more inliers rotate up to 30°. Every fine answer has at least 145 inliers, so **for fine answers the gate is "rotation ≤ 30°" only**. The 15° limit applies only to candidates under 100 inliers, which matters only to verify-accept and the two-pass.
- **Evidence is mixed:** scale check off was measured better on the older engine (Thermal-UAV small 0.70 → 0.78, `ir_default.py`). The 4 Dec PARAM run (stock s250) found scale check on: d1 equal, dev2 +0.0054 with one wrong answer removed.
- **Do:** do not change it before the freeze. Next test: scale check on at ±0.30 on Thermal-UAV and HyTES with masks.

### 5. Inlier bars
- **What:** 145 for top 5, two-pass and gsd retry; 188 for ranks 6–30 and centre; ×1.5 below 1 km (218 / 282).
- **Do:** keep. The ×1.5 came from low-altitude impostors, not d1.

### 6. Two-pass
- **What:** a near miss (10 to bar−1 inliers) is matched again on a tight crop and must clear the candidate's own bar and the gate (15° rotation: called without inliers).
- **Weak:** its result is never offered to verify-accept.
- **Do:** keep.

### 7. Check before each proposal is sent
- **What:** a passing candidate is sent at once, so a deadline still writes it, but only if it is not ambiguous against the candidates seen so far.
- **Risk:** a rival found later (ranks 6–30) cannot stop a proposal the deadline has already written.
- **Do:** keep. Holding proposals back would lose answers at the deadline.

### 8. Final ambiguity veto
- **What:** refuse when a candidate whose matched ground point is more than 8σ away has at least half the inliers (`ambiguity_rho 0.5`, `ambiguity_pos`, `ambiguity_min_sigma 8`). In the shipped order (`veto_before_verify: true`) it runs before verify, on fine answers only.
- **Evidence:** removing it gave 16 new answers beyond 8σ on the team's masked HyTES / Thermal-UAV sets (`endterm_best.json` comment, 4 Dec).
- **Weak:** rho 0.5 has no sweep. Rivals include candidates that failed the gate.
- **Do:** keep. A rho sweep after the freeze, on masked sets (not d1/dev2).

### 9. Verify-accept: geometry gate
- **What:** an unanswered frame is answered by the best of the 8 highest-inlier candidates if verify z ≥ 5, z ≥ 1 above any candidate on a tile more than 600 m away, and at least 20 inliers. Runs after the gsd retry (`verify_mid 3.5`) and at the end of the chain.
- **Hole:** candidates are saved for verify **whether or not they passed the geometry gate**, so verify can answer with a match the gate rejected.
- **Fix:** `verify_gate_only` (`fine_over`). Gate-rejected candidates are still scored and still count as far rivals for the z margin, but cannot win. It can only remove answers.

### 10. Verify-accept: ambiguity veto
- **Hole:** in the shipped order, **verify answers are never vetoed** (neither `verify_mid` nor the end-of-chain verify). Verify's own far check compares z against tile centres more than 600 m apart, not matched positions, and sees only the top 8.
- **Why not simply veto them:** a verify answer can have 20 inliers, so any far candidate with 10, including junk homographies, would refuse it.
- **Fix:** `veto_verify` (`fine_over`). The position veto also checks verify answers, counting only rivals that passed the geometry gate. A refused `verify_mid` answer lets the later stages continue. A refused end-of-chain answer is withdrawn like a fine one. Left off in the submission config: 10b and 10c already strengthen verify's own rival check.

### 10b. Verify-accept: far rivals by tile centre
- **Weak:** the z margin compared the winner with candidates on tiles whose centres are more than 600 m apart. Two tiles that matched the same spot counted as rivals, and a rival on the winner's own tile that matched elsewhere was missed. 600 m is also far more than 8σ at low altitude.
- **Fix:** `verify_far_pos`. A rival is a candidate whose matched ground point is more than 8σ (`ambiguity_min_sigma`) from the winner's, as in the position veto. A candidate that cannot be placed counts as a rival.

### 10c. Verify-accept: rivals only in the top 8
- **Weak:** only the 8 highest-inlier candidates were scored, so a rival with a strong edge peak but fewer inliers was never seen.
- **Fix:** `verify_pool 16`. The top 16 are scored; only the top 8 can win, as before. Verify z runs on the GPU (`v2_verify: fused`), so the extra calls are cheap. Not yet timed on the Orin. Still unseen: candidates under 12 inliers, and footprints too small to score.

### 10d. Verify-accept: two-pass never verified
- **Gap:** the two-pass result did not go through the path that saves verify candidates, so a near miss it tightened could not be recovered by verify.
- **Fix:** `verify_two_pass`. Its result joins the verify candidates, with its own gate result and the raw crop and query of the near miss.

### 11. Withdrawing a sent proposal
- **What:** when the final veto refuses the answer, a proposal already sent is withdrawn (`revoke`, TM7 fix).
- **Not on:** `revoke_weak` (withdraw a sent proposal under 60 inliers when the frame ends unanswered). On the older engine it cut impostor false accepts 43 → 18 with 0 new wrong answers (`nadir-final` `BEST_RESULT.best-ship.md`).
- **Do:** test `revoke_weak: 60` on masked sets.

### 12. Position solve checks
- **What:** scale consistency (matched scale more than 20 % off the height used → use the image's height, clipped 0.6–1.6), compass guard (rotation beyond 7° turns the camera-foot offset), DEM gate (relief under 20 m is treated as flat).
- **Weak:** none of them refuses. A match whose scale is wildly off is more likely wrong than the height is.
- **Do:** later, measure answer error against `scale_raw` (already logged in `height_notes`) and refuse beyond a bound if wrong answers cluster there.

## After the fine stage

### 13. 86-version search
- **What:** turned off in the submission config on 4 Dec (`26718ba`, `fallback: false`). Its spot only went on an unscored `no_match` row.
- **Done:** no action left.
- **Note:** the board runs (J0091, J0092) were measured with it on; only timing differs.

## How to test

Paired run of the submission config `the_chosen_one_w` against `tcw_baseline` (the config before this review) on the same frames and store (`tools/modal/read_pair.py`): d1, dev2, and the masked / impostor sets. The switches have no thresholds, so d1 and dev2 can judge them. Keep the change if it adds no wrong answers and loses no significant points; else ablate with the single-switch arms `tcw_vgate`, `tcw_vveto`, `tcw_vcoarse` (each = `tcw_baseline` + one switch).

Also time it on the Orin: `verify_pool 16` doubles the verify z calls.

Checks: `tests/check_position_veto.py` (verify cases, including the holes as they were), `tests/check_veto_drops_coarse.py`.
