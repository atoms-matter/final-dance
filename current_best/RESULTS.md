# New dev set (18 Nov 2026): current best pipeline, 500 frames

## Run
| | |
|---|---|
| Data | 500 LWIR frames (`d1/images` + `metadata.csv`) and 4 Cartosat-3 PAN tiles (2684532111/121/171 from 16 Mar 2024, 268453231 from 10 Mar 2023; UTM 42N, 0.28 m). Copied from Ayush's Modal volume `drive-data`; all 32 files sha256-identical. |
| Pipeline | Current best `hif_s250_bf_fit_x105` (CURRENT_BEST.md): s250 brute force (`NADIR_COARSE_ONLY=1`, `loftr_thr 0`), RANSAC 8 px, `match_canvas fit`, bars 145/188/188/322. No abstention. |
| Engine | repo_v4 plus the patched files in `engine_snapshot`. 11 of these files were checked against the cluster (identical); the cluster disk was hanging, so the rest could not be checked. |
| Prior | `run_local.py` without `--prior-sc`: the search centre is uniform over the 5 km disk around the truth, hashed from the file name (the organisers' harness). Offsets: min 105 m, median 3,427 m, max 5,000 m. The CSV's `lat_sc`/`lon_sc` equal the truth and are not used. |
| Hardware | Modal (account aayantejani1312), 10 x L40S, one pipeline process per GPU, 27 s budget. |
| Map preprocessing | 1.59 h on one L40S, 28.3 GB: token levels L0-L14, bank sides 256-4096 m, CFOG 2-32 m. |
| Integrity | Smoke test of 6 frames passed with 0 error lines. Full run: 500/500 frames, 0 missing, 0 error lines in the 10 shard logs. |

## Result: accuracy 0.7716 (points / 10 / frames), 0 wrong answers
| | |
|---|---|
| Points | 10 x 261, 6 x 193, 3 x 30, 0 x 16 |
| Answered | 484 of 500. None of the 16 unanswered frames is wrong: 12 fallback_guess, 3 flat_guard, 1 coarse_guess. |
| Answered error | median 12.4 m, p90 38.3 m, max 88.6 m |
| Median time | 2.6 s |

| altitude (m) | frames | accuracy | 10 | 6 | 3 | no answer | median s | > 27 s |
|---|---|---|---|---|---|---|---|---|
| 0-200 | 61 | 0.7393 | 25 | 31 | 5 | 0 | 3.8 | 4 |
| 200-400 | 83 | 0.8831 | 61 | 19 | 3 | 0 | 2.2 | 1 |
| 400-700 | 100 | 0.8710 | 70 | 27 | 3 | 0 | 1.6 | 0 |
| 700-1000 | 65 | 0.8277 | 37 | 28 | 0 | 0 | 2.0 | 0 |
| 1000-1500 | 104 | 0.7231 | 47 | 44 | 6 | 7 | 2.6 | 0 |
| 1500-2100 | 87 | 0.5897 | 21 | 44 | 13 | 9 | 3.7 | 1 |

## Reading
- **Safety holds on new ground: 0 wrong answers in 500.** The bars that were calibrated on dev did not let a single look-alike through here.
- **The losses are mostly precision, not misses.**
  - 193 answers score 6 and 30 score 3.
  - Only 16 frames are unanswered (all above 1,000 m).
- **High altitude is the weak band** (as HyTES is on dev):
  - 1,000-2,100 m is 191 frames (38 %), at 0.66;
  - 200-1,000 m is 0.86-0.88.
- **The 0-200 m band is precision-limited.**
  - At 100 m the 10-point radius is about 8.5 m (sigma floor 8 m).
  - 31 of 61 answers land at 6.
- **Timing (as run on Modal):** 6 frames went over 27 s.
  - 4 of them were the first 1-2 frames in their container (cold start: map stores and the raw-tile crop reader warming up).
  - All but one are below 230 m. Low altitude reads crops from the raw 11 GB tiles.
  - run_local scores the last answer given before the clock ran out, as before.
  - If every frame over 30 s counted as no answer, accuracy would be 0.7670 (-0.0046).
  - L40S timing is not Orin timing.

## Compare (different data, so not a ranking)
| set | accuracy |
|---|---|
| Current best on dev, primary | 0.8553 |
| Dev groups: tuav | 0.9279 |
| Dev groups: P4 | 0.8557 |
| Dev groups: HyTES | 0.7824 |
| Old d1raw (100-350 m) | 0.9264 |
| This set at 100-400 m | 0.82 (144 frames) |

## Files
- `results/best_newdev/newdev_exact.jsonl`: one line per frame, with the full debug record.
- `results/best_newdev/SUMMARY.md`, `results/best_newdev/parts/` (shard logs and keys), `results/STATUS.txt` (orchestrator log).
- `nadir_modal.py`: the app (prep, check, shard, orchestrate).
- `xfer/`: the one-off sha256-checked copy between the two Modal accounts.

## Where the points go (analysis, 18 Nov)
Points missing from a perfect score: 500 x 10 - 3,858 = 1,142.
- **1. A camera boresight bias. The biggest by far, worth about +0.08 held out.**
  - Errors are rotated into the drone frame using the CSV yaw. There, they lean consistently forward and to the right:
    - forward = 0.6 m + alt x tan(0.52 deg);
    - right = -2.9 m + alt x tan(0.79 deg);
    - at 1,500-2,100 m that is 22 +- 2 m forward and 25 +- 2 m right.
  - On the map the mean is small (N 2.2 m, E 2.5 m), so this is not a map registration offset. It is a fixed angle between the camera and the attitude the CSV reports.
  - Correction tested with 2 folds (fit on one half by file name, score the other):
    - points on the 478 fine answers go from 3,805 to 4,217 (+412), which is **+0.0824 accuracy (0.7716 -> about 0.854)**;
    - the two folds' angles agree to within about 0.2 deg;
    - the largest gain is at 1,500-2,100 m (+166 points; median error 41.5 -> 19.9 m).
  - Not an attitude-convention bug:
    - a pitch or roll sign or axis mismatch would make the error scale with each frame's own attitude (coefficient about -2); the measured coefficients are +0.014 (pitch) and +0.022 (roll);
    - there is a +0.077 leak of pitch into the right-hand error, which fits a camera mount rotated a few degrees in yaw.
  - The uncorrected ground point (no attitude) is 24-318 m off, so the pipeline's ray correction is doing its job. The residual is the mount angle.
- **2. High-altitude no-answers: 16 frames, at most about 0.032.**
  - All are above 1,000 m. Fine matching ran on every one (27-55 candidates), but the best window had only 50-138 inliers, under the 145 accept bar.
  - In 4 of them retrieval's rank-1 was within 100 m of the truth, so these are near-misses at the bar, not retrieval failures.
  - The other 3 are the flat_guard frames at about 2,000 m (featureless terrain).
  - Same weakness as HyTES on dev. (Correction, 18 Nov: canvas fit does NOT shrink anything on this camera; every canvas here is <= 640, see the F1 run below.)
- **3. Low-altitude precision (0-200 m: err/sigma 1.19).** The 10-point radius is about 8.5 m. The bias correction helps little here (+17 points); this is matching and ray precision.
- **4. Timing.** 6 frames went over 27 s, mostly a container's first frames, at low altitude. That costs -0.0046 if counted as no answer. It is an artifact of the Modal run.

## What was not verified (honest list)
- 21 engine files come from `engine_snapshot`. Only 11 were checksum-matched to the cluster's `repo_bench`; the cluster disk hung on the rest.
- The descriptor heads come from `mvp_scratch/MVP_Orin/weights` (sha256 boq ec6e9fc0..., megaloc aafa7e4f...). They are not checksum-matched to the cluster's `stock_heads` (cluster unreachable).
- The Python environment is the laptop repro's pinned env (torch 2.11/cu130, kornia 0.6.11 via pydeps), not checked against the cluster env.
- What the checks do cover: s250 sha256 matches, the arm JSON is identical, and the attitude convention passes. Retrieval behaves: only 37 of 484 answered frames had a rank-1 more than 1 km off.
- These gaps could move retrieval slightly. They cannot cause the body-frame angle bias in item 1, which is geometry.

## Boresight test (18 Nov, rule fixed before running)
- **Model:** the engine's own `boresight_deg = [along, cross]`, a fixed camera-mount angle applied to the ray answer.
- **Replay:** the engine's exact formula on the logged answers (`boresight/cv_boresight.py`).
- **Validation:** 5-fold CV with spatial blocks (1 km cells, so no neighbouring frames on both sides).
- **Rule:** every fold must gain, and there must be no new wrong answers. **PASS.**

| | accuracy |
|---|---|
| Current best, no correction | 0.7716 |
| Spatial-CV held-out (the honest estimate) | **0.8432 (+0.072)** |
| Fold gains (points) | +30 / +84 / +107 / +95 / +42 |
| Fold angles (deg) | along -0.51 to -0.61, cross -0.57 to -0.75 |

Real engine run, arm `hif_s250_bf_fit_x105_bs` (`boresight_deg [-0.535, -0.651]`, fitted on all frames, so in-sample):
- **0.8458**, 0 wrong, 482 answered;
- the replay predicted 0.8526;
- 475/500 frames are identical to the replay;
- the 25 that differ go both ways (+41 / -75 points).

That gap is the pipeline's own run-to-run variation. On the same frame and the same window, the ground point moves between runs:
- median 0.3 m; 112 of 475 frames by more than 2 m; at most 84 m;
- the likely cause is RANSAC sampling;
- so one 500-frame run carries about +-0.007 noise.

**Not general:**
- the old d1 calibration (k = 0.0127, -0.0185, a different airframe) applied here gives 0.6434 (-0.128);
- the wrong sign gives 0.5866;
- 2 x the angle gives 0.7412; 0.5 x gives 0.8380.

So only ship it keyed to this camera (fx 202.4, same distortion), or estimate it online.

## FoggyMIND branch (atoms-matter/MVP_Orin@FoggyMIND, 6ad3d5b) on the same 500 frames
- **Setup:** the branch's own code as committed, the same map preprocessing (its format matches), the same 5 km prior, scorer and budget. None of the hif benchmark env switches were set.
- **Arms (`fine_mode`):**
  - `S` = the branch's shipped LoFTR chain (control);
  - `Q` = the FoggyMIND + LoFTR hybrid (the branch default);
  - `S+Q` = the chain, then rule Q when it finds nothing.

| run | accuracy | 10 | 6 | 3 | 0 | -20 | answered | median s |
|---|---|---|---|---|---|---|---|---|
| **our current best** (`hif_s250_bf_fit_x105`) | **0.7716** | 261 | 193 | 30 | 16 | 0 | 484 | 2.6 |
| our current best + boresight (this camera only) | 0.8458 | 338 | 139 | 5 | 18 | 0 | 482 | 2.1 |
| branch S (its LoFTR chain, control) | 0.7116 | 233 | 194 | 28 | 44 | 1 | 458 | |
| branch Q (default) | 0.7068 | 229 | 206 | 36 | 24 | 5 | 478 | 1.8 |
| branch S+Q | 0.7318 | 241 | 206 | 31 | 18 | 4 | 484 | 1.1 |

By altitude, accuracy:

| run | 0-200 m | 200-400 | 400-700 | 700-1000 | 1000-1500 | 1500-2100 |
|---|---|---|---|---|---|---|
| ours | 0.739 | 0.883 | 0.871 | 0.828 | 0.723 | 0.590 |
| Q | 0.721 | 0.849 | 0.843 | 0.778 | 0.611 | 0.466 |
| S+Q | 0.738 | 0.867 | 0.851 | 0.817 | 0.623 | 0.528 |

- **FoggyMIND's own contribution (S+Q vs S): +101 points (+0.020).**
  - Its fallback answered 26 frames the chain left unanswered: +61 points net, including **4 wrong answers** (-80).
  - The rest is run-to-run noise: 23 other frames changed, which is the size of the noise measured above.
- **Rule Q as the main fine stage:** -0.005 against its own chain; 45 FoggyMIND-only answers average 4.04 points with 4 wrong.
- **Every FoggyMIND wrong answer is at 1,000-2,000 m, 360 m to 6.3 km off.**
  - The branch tuned rule Q on d1 (100-400 m), and its last commit says it does not generalise to MeteorCrater / ControlledRelease.
  - This set agrees: its gains are low-altitude-shaped, and this set is 38 % above 1,000 m.
- **Our current best beats the branch's whole pipeline by +0.040 (vs S+Q) and +0.065 (vs Q), with 0 wrong answers.**
  - Our best is 0.060 above the branch chain. That gap is the hif work (s250 brute force, canvas fit, bars) on this new map.
- **Not measured:** FoggyMIND as a fallback on top of OUR best (our best leaves 16 frames unanswered, against S's 42). The gain there is capped by those 16 high-altitude frames, and the wrong-answer risk sits in the same band.

## FoggyMIND rule Q as a fallback on OUR best (18 Nov)
- **What was run:** our current best plus the branch's rule Q, used only when our chain finds nothing.
- **Code:** `foggymind/` and `nadirx/foggymind_q.py` byte-identical to 6ad3d5b, plus the branch's 3-line `S+Q` hook in our `pipeline.py`. The hook runs only with 5 coarse places and more than 3 s left.
- **Arms:**
  - LoFTR floor 30 (verbatim);
  - floor 124 = 30 x (our accept bar 145 / the branch's 35), because our brute-force matcher yields far more inliers.
- **Rule, fixed before running:** gain > +0.007 (the run noise) and 0 wrong answers.

| arm | accuracy | vs best | rule Q answers | of which wrong | -20 total |
|---|---|---|---|---|---|
| our best | 0.7716 | | | | 0 |
| + rule Q, floor 30 | 0.7420 | -0.030 | 11 (-164 points) | 9 | 9 |
| + rule Q, floor 124 | 0.7656 | -0.006 | 3 (-30 points) | 2 | 2 |

**Verdict: FAIL, both arms. Do not adopt.**
- Every frame our best leaves unanswered is above 1,000 m.
- There, rule Q's answers are mostly wrong: 9 of 11 at floor 30, 2 of 3 at floor 124, between 147 m and 7.3 km off.
- The few frames it rescues correctly (e5a76a91 at 3 m, dc88dc1f at 16 m) do not pay for the -20s.

**Run-integrity note.** A first attempt at these two arms (results/*_INVALID_noswitches, 0.7276 / 0.7496) was invalid:
- my runner had cleared NADIR_COARSE_ONLY / NADIR_RANSAC_PX / HIF_ALLOW_CKPT for every code path except /w/repo, not only for the branch's code;
- so our chain ran without brute force and with 3 px RANSAC;
- it was caught because high-altitude frames lost answers on frames where rule Q never ran;
- fixed (the switches are cleared only for /w/repo_fm), and the smoke frames re-checked against the baseline before trusting the rerun.

The baseline, boresight and branch runs were not affected.

## Where exactly we lose, and what to try (analysis, 18 Nov)
**Ledger** (points lost against a perfect 5,000):
- Current best: 1,142 = precision 982 + unanswered 160 + wrong 0.
- With boresight: 771 = precision 591 + unanswered 180.
- The two bands above 1,000 m hold 55 % of what is left.

**Measured, and what each result means:**

| check | result | meaning |
|---|---|---|
| Retrieval recall (truth within 300 m of a top-5 spot) | 100 % below 1,000 m; 98 % at 1,000-1,500 m; 92 % at 1,500-2,100 m; all 30 spots: 99 / 98 % | retrieval is fine; above 1,500 m about 7 frames need more than 5 candidates |
| Unanswered frames with truth in the top 5 | 11 of 18 | the matcher had the right window but did not accept it |
| Correct window vs the best window more than 1 km away, above 1,000 m | correct wins in 182 / 182 matched frames (100 %) | the absolute bar (145) is the problem, not the matcher; a relative (gap) rule rescues 7 of 11 (inl >= 80 and >= 1.5 x best far) with 0 far accepts on these frames (in-sample, needs an impostor test) |
| RANSAC jitter (same window, 2 runs) | median about 0; p90 13 m at 1,500+ m | averaging 2 runs: +0.0006, not a lever |
| Height (matched scale says AGL is 2-5 % above the CSV alt) | height_match alone +0.003; with boresight 0.795 (worse than 0.843) | the matched height is too noisy, not a lever |
| Error vs tilt (above 700 m) | 12-30 deg tilt: 25.8 m; 0-8 deg: 8-13 m; corr 0.34 | a per-frame attitude error that grows with tilt (manoeuvres, attitude/image timing); the main residual at high altitude |
| PnP instead of ray | worse in every tilt band (26-79 m) | planar PnP is not a lever |
| Lens distortion | undistorted (frame.py -> D1.undistort) | not a cause |
| Low altitude (0-200 m) | 132 points lost; jitter 0; median 8.8 m vs sigma 8.2 m | near the floor (GPS truth noise, attitude noise); little to gain |

**What to try, ranked by measured headroom:**
1. **Boresight, keyed to this camera:** +0.072 CV (done; only valid for fx 202.4).
2. **True brute force at the fit canvas (F1, `NADIR_FIT_DIRECT=1`).**
   - Above 1,000 m the big canvases run the resized MINIMA wrapper, with median 393-444 inliers.
   - True bf should raise inliers, which helps both acceptance and precision exactly where we lose.
   - Not measured on any set yet. One Modal run.
3. **A relative (gap) accept rule above 1,000 m:**
   - about +0.008 to +0.012 (7-9 rescues);
   - must be fixed on a fold and then pass an impostor (truth-masked) run before it ships.
4. **Top-8 instead of top-5 candidates above 1,000 m:**
   - the time is unused (median 2.1 s of 27 s);
   - targets the 7 unanswered frames whose truth is outside the top 5;
   - pairs with 3.
5. **Attitude per frame at high tilt:** the largest remaining precision loss, but no measured lever yet (PnP fails). It needs an image-based tilt estimate or an attitude/time-sync model. Research, not a quick win.

**Dead ends measured here:** FoggyMIND fallback, height match, RANSAC averaging, PnP answers.

## True brute force at the full canvas (F1), run `fitdirect_newdev` (fixed before the result, 18 Nov)
- Change: the current best arm, unchanged, plus `NADIR_FIT_DIRECT=1` (the s250 matcher at the fit canvas itself, no shrink to 640, no fine stage). `NADIR_PATH_TRACE=1` logs the path of every match call.
- Reason: above 1,000 m the fit canvas is larger than 640 px, so today it runs MINIMA's standard LoFTR on a shrunk image; that is where the points are lost.
- Decision rule: (1) trace shows the direct path on >= 95 % of calls (else the test did not test the change); (2) gain over best_newdev (0.7716) > +0.007 (run noise); (3) wrong answers not above 0; (4) no out-of-memory or budget blow-up. Passing here is not adoption: the bars were calibrated on the old path, so a winner still needs the 4,010-frame dev + impostor run with bars re-tuned.
- **Result: 0.7772, 483 answered, 0 wrong (best_newdev 0.7716). Fails rule (2): +0.0056 is inside run noise.**
- **Why: the test changed nothing on this set.** The trace shows 7,928 match calls, all direct, and every canvas has a long side of exactly 640 (480-640 x 640). The old code also takes the direct path when the long side is 640, so best_newdev already ran true brute force on every frame. 466/500 frames score the same; the rest is RANSAC noise. My earlier claim that high-altitude canvases here are shrunk to 640 was wrong: that comes from the Thermal-UAV dev frames (canvas up to 704 px), not from this camera (327 x 243 query).
- Per band (new / best): 0-200 0.726/0.739, 200-400 0.883/0.883, 400-700 0.879/0.871, 700-1000 0.834/0.828, 1000-1500 0.726/0.723, 1500-2100 0.614/0.590.
- Side use: a second run of the same pipeline, so the run noise estimate is about +-0.006.

## Why this set scores 0.77 when old d1raw scored 0.93 (18 Nov)
Same camera type (d1: 320 x 256, f 200; here: 327 x 243, fx 202). The gap breaks down as follows.
1. **Altitude mix (the largest part).**
   - d1raw is 100-350 m only, median 148 m. This set is 100-2,016 m, median 710 m, with 74 % of frames above 350 m.
   - Here, above 1,000 m scores 0.662 (0.779 with boresight); 400-1,000 m scores 0.854 (0.915 with boresight).
   - d1 never tested these altitudes.
2. **Camera mount angle: +0.080 here (replay; real engine 0.8458).**
   - It is about 0.5 / 0.65 deg on this aircraft. The error grows with height, so at 1.5-2 km it costs 20-25 m.
   - d1 had one too (1.2 deg sideways) but only flew at 100-350 m, so it cost little there. That correction was parked, not applied, in the 0.926.
3. **A map offset of about 6 m east on tile 2684532121 (16 Mar 2024), which holds 279 of the 303 fine answers below 1,000 m.**
   - After the boresight correction, the mean error is N +0.3 m, E +5.9 m. It is about the same at every heading and every height below 1,000 m (E +8.1 / +5.4 / +4.7 / +4.9 m by band).
   - The neighbouring tile 2684532111 shows N +4.6, E +1.2 m (24 frames). A different offset per tile points to the satellite map's registration, not the matcher. GPS truth error cannot be ruled out without an independent reference.
   - Removing it at 100-350 m: median error 6.7 -> 4.4 m (d1 older pipeline: 5.0 m).
   - Worth in replay: boresight 0.8520 -> 0.8826 (+0.031). This is in-sample: the offset was measured on these frames.
4. **At the same altitude the matcher itself is fine:** 100-350 m answers 100 % of frames (d1raw older pipeline: 92 %).

Summary: 0.77 = d1-like quality at low altitude, minus about 0.08 for the mount angle, about 0.03 for the map offset, and the rest at 1-2 km, which d1 never had. Corrections 2 and 3 are per aircraft / per map, so they need a calibration step, not a tuned number.

## Using only images + map: what can be recovered (18 Nov)
### Mount angle from the images alone (no ground truth)
- Method: every answer also logs an image-only camera pose (planar PnP against the map). Per frame it is noisy (the reason PnP lost as a position). But its offset from the attitude-based ray, rotated into the aircraft frame and divided by height, has a median over many frames that is the mount angle.
- Result: 473 frames, median along -0.689 deg, cross -0.737 deg. The ground-truth fit was -0.535 / -0.651.
- Replay score (best_newdev rays):

| Mount angle used | Score |
|---|---|
| None | 0.7700 |
| Self-calibrated, all frames | **0.8440** |
| Ground-truth fit | 0.8520 |

- Robustness: estimated from half the frames 0.8434 / 0.8196; from below 700 m only 0.8450; from above 700 m only 0.8158. Every variant gains +0.045..+0.075.
- No truth is used, so this is allowed by the constraints. It needs many frames from the same aircraft: a batch, or a running estimate over a flight. Not yet in the engine; replay only.

### Map offset: not recoverable
The map is the only position reference, so a shift of the map relative to true GPS is invisible from images + map.

### Height
- `alt` is above the take-off point; the CSV gives the take-off ground elevation (`alt_takeoff_pt_dem` = 191 on all 500 frames). The engine uses height_agl = alt, i.e. it assumes the ground under the aircraft is at take-off level. There is no DEM in this map folder (the engine's DEM option is off).
- The image scale against the map says the aircraft is 2-5 % higher than `alt` (median +7 m at 100-200 m, +10 m at 200-700 m, +15..22 m at 0.7-1.5 km). That fits ground a little below take-off, or a focal length about 3 % off (d1 showed a similar 6 %).
- Effect on position is small: height only enters via the tilt offset, and 10 m x tan(5 deg) is about 1 m. Using the matched height for the ray was tested earlier and was worse (0.795 vs 0.843).

## Constraint (user, 18 Nov): frames arrive one at a time, metadata + map only
- Nothing can be calibrated across frames. The boresight correction (ground-truth fit) and the image-only self-calibrated mount angle are both ruled out; they stay diagnostics only. **The deployable figure for this set is 0.7716.**
- A per-frame alternative was checked: blending this frame's own PnP pose into the ray answer. It is worse (PnP weight 0 / 0.25 / 0.5: 0.7700 / 0.6916 / 0.5150, replay).
- Of the gap to d1, about 0.08 (mount angle) and about 0.03 (map offset) are therefore not addressable. The addressable part is the high-altitude matching and accept decisions, with every threshold fixed on the 4,010-frame dev set, not here.

## Where exactly we lose under the per-frame rule (18 Nov, measured on best_newdev)
**Correction to an earlier answer:** the query IS untilted. The engine default is `OBLIQUE = "b"` (fine_bs/nadir/ir_default.py:33): the query is rectified with its own yaw / pitch / roll before matching, and the position is the ray-corrected ground point. The debug records (tilt_deg, valid_fraction, used = ray) come from that path.

Ledger (score 0.7716, 1,142 points lost):

| Cause | Worth | Fixable one frame at a time? | Evidence |
|---|---|---|---|
| Camera mount angle (~0.5 / 0.65 deg) | ~0.08 | Only if the image gives a better attitude than the CSV (today it does not) | Ground-truth fit +0.080; same in every fold |
| Map tile offset (~6 m E on 2684532121) | ~0.03 | No (the map is the only reference) | Constant over headings and heights below 1 km; different on the next tile |
| Random per-frame error: attitude noise ~0.6 deg (h x 0.6 deg, dominant above ~400 m) plus a ~4 m floor | 0.770 -> 0.833 if it were 0; -25 % noise = +0.042 | Same condition as the mount angle | Residual after the two offsets: 4.2 / 7.2 / 17.5 m by band = 0.50 / 0.59 / 0.73 sigma |
| Unanswered: 16 frames, all >= 1,057 m (12 fallback_guess, 3 flat_guard, 1 coarse_guess) | <= 0.023 (at 7.2 pts per answered high frame) | Yes: accept rule, more candidates | Best window 50-138 inliers vs bar 145 |
| Matcher repeatability | ~0 | — | Two identical runs differ by 0.2 / 0.5 / 0.7 m median |

### The one per-frame lever on the biggest losses: image attitude (PnP) is far worse than it should be
- Per frame, the PnP attitude differs from the CSV attitude by a median 3.9-4.7 deg in every band. The CSV attitude, after the mount angle, is right to about 0.6 deg, so PnP is the noisy one: its position is 15.8 / 38.2 / 101.5 m off vs ray 8.1 / 9.2 / 25.6 m.
- Expected precision: with a 78 deg field of view, 400-800 inliers and about 3 px reprojection, a planar pose should be good to about 0.1 deg (rough estimate). 4 deg is about 40x worse, so something in the input limits it.
- Suspects, untested:
  - coarse-only matches on the 8 px grid, with RANSAC at 8 px (good for position, weak for the perspective terms);
  - the rectified window covers only about 60 % of the query (valid_fraction 0.6), so the points have a smaller spread;
  - a modelling error in the rectified-window to camera-pixel mapping.
- If the image attitude reached about 0.3 deg, it would remove most of the mount angle AND the random attitude noise, frame by frame, with no calibration. The ceiling is up to about +0.1. If it cannot, nothing per frame can reach those two losses.

Per-frame ceiling without a better image attitude: about 0.833 + 0.023 = about 0.856, and only if the random error went to zero, which it cannot.

## PnP attitude diagnostic, run `pnpdiag_newdev` (plan fixed before the run, 18 Nov)
- Run: the current best arm on a copy of the engine (`/repo_dump`) that saves, for every answer, everything planar PnP uses (`NADIR_DUMP_DIR`): the inlier pairs, H, the rectifier (K, R, h, window metadata, rectified image), the map tile, the crop gsd and the attitude. The answers are unchanged.
- First check: the run reproduces best_newdev within noise. Otherwise the hook changed something.
- Reference attitude, for diagnosis only: CSV attitude plus the ground-truth mount angle.
- Offline tests:
  - S1 grid / tolerance: refit the pose on the tightest-residual inliers and with LM refinement. If the attitude error falls by half or more, the coarse grid and 8 px RANSAC are the limit.
  - S2 coverage: attitude error against how much of the frame the inliers cover. A strong correlation points to too little spread.
  - S3 model: residuals of the map points projected through the reference pose. A systematic (radial / scale) pattern means a model error, such as a focal or height scale error.
- Goal: does any fix bring the PnP attitude to <= 0.5 deg median from the reference? Only then is it worth an engine change, with thresholds fixed on the dev set.
### Result (runs pnpdiag_newdev 0.7742 and pnpdiag2_newdev 0.7756, both reproduce best_newdev 0.7716 within noise; scripts in pnpdiag/)
1. **The 4 deg was mostly heading, not tilt.** Of the CSV -> PnP rotation (camera axes, median over 482 frames):
   - about +1.9 deg is about the optical axis, i.e. heading;
   - the tilt part is -0.56 / -0.39 deg, the same direction as the ground-truth mount angle.
   - LM refinement brings the total from 3.9-4.7 to 2.4-2.8 deg.
2. **The PnP pose is precise but biased per frame.** Bootstrap noise is only 0.14-0.22 deg, yet the pose sits 2-3 deg off the CSV. The residuals show no radial (model) pattern (-0.1 to -0.3 px per 100 px), and coverage barely matters (corr -0.25).
3. **Using the image's own tilt, per frame (answered frames; CSV tilt = 0.8004):**

| Tilt source | Score |
|---|---|
| Engine points | 0.6764 |
| Control re-match (coarse, 8 px; reproduces the engine) | 0.7091 |
| Sub-pixel fine-stage re-match (3 px) | 0.5300 (only 127 inliers vs 617) |
| Blends of engine and CSV tilt (first run) | 0.25: 0.7928, 0.5: 0.7708, 1.0: 0.6528 (weight picked on this set, not trusted) |

4. **Image heading instead of CSV yaw** (ray offset turned about the vertical): 0.7627 one sign, 0.7930 the other. Both are below 0.8004.

**Verdict: suspects 1-3 are not the cause.**
- The grid is not the cause: sub-pixel matching is worse.
- Coverage is weak.
- No model error was found: the control reproduces the engine, and the residuals show no radial pattern.

The limit is physical. In this 78 deg, 320 x 256 camera, 1 deg of tilt moves the frame edge by only about 2 px (f x tan^2(39 deg) x 1 deg). Thermal-to-optical matches have correlated errors of about 3 px (grid, modality, terrain relief), so the image cannot measure tilt to better than about 1-2 deg. The CSV attitude (about 0.6 deg plus the mount angle) is better. **Per-frame image attitude is closed as a lever on this camera.**

**Deployable headroom on this set, per frame:**
- the unanswered high-altitude frames (<= +0.023, with a -20 risk per wrong accept);
- noise-level changes.

The rest of the gap to d1 (mount angle ~0.08, map offset ~0.03, attitude noise at 1-2 km) is not reachable from one frame plus the map.

## FoggyMIND update (fb1b50a) + looks + rank-1 padding on our best (plan fixed before the runs, 18 Nov)
- Engine `/repo_exp`: our best (`hif_s250_bf_fit_x105`) plus (a) FoggyMIND's new fallbacks S+Qg / S+L1+Qg, ported verbatim (L1 >= 4 inliers, Qg = CFOG and MIND peaks within 1 sigma), run only when our chain finds nothing; (b) `rank1_pad`: the rank-1 candidate's matching windows are pad x the query canvas (true brute force at that size, NADIR_FIT_DIRECT=1).
- Arms: looks off; rank1_pad 1.5; rank1_pad 1.5 + looks off; S+L1+Qg; S+Qg.
- Baseline noise: the same best pipeline scored 0.7716 / 0.7742 / 0.7756 / 0.7772 in four runs (mean 0.7747).
- Rule: a gain must be >= +0.010 over 0.7747 with 0 wrong answers to go to the 4,010-frame dev + impostor test. A wrong answer here is a red flag. "Looks help" if looks-off loses >= 0.010.
### Result (all 500/500 frames, 0 error lines)

| run | accuracy | answered | wrong | <350 / 350-1000 / >=1000 m | vs baseline mean (paired) |
|---|---|---|---|---|---|
| best, 4 runs (noise) | 0.7716-0.7772 | 482-484 | 0 | 0.81 / 0.86 / 0.66-0.68 | -0.003..+0.003 |
| looks off | 0.7738 | 484 | 0 | 0.811 / 0.849 / 0.677 | -0.0008 (41 better, 35 worse) |
| rank-1 pad 1.5 | 0.7748 | 483 | 0 | 0.804 / 0.862 / 0.673 | +0.0001 (30 / 34) |
| rank-1 pad 1.5, looks off | 0.7728 | 483 | 0 | 0.802 / 0.863 / 0.668 | -0.0019 (45 / 44) |
| S+L1+Qg (FoggyMIND default) | 0.7434 | 495 | **9** | 0.810 / 0.858 / 0.591 | **-0.0312** |
| S+Qg | 0.7320 | 495 | **11** | 0.810 / 0.853 / 0.565 | **-0.0427** |

- **Looks: no effect on our best.** Answers come from the shifted looks (ranks 2-3 in the list) on 301 of 478 frames, but rank 1 had already passed the bar on 296 of them. The look just had about 19 % more inliers in the same place. With looks off, the same places are found from rank 1.
- **Rank-1 padding 1.5: no effect.** The padding was applied (rank-1 inliers and times change per frame; median rank-1 inliers 502 -> 513).
- **FoggyMIND fallback: fails (9 / 11 wrong answers, all at 1,057-1,533 m).**
  - It runs only on the 11-12 frames our chain leaves unanswered and answers all of them: S+L1+Qg 2 right, 9 wrong; S+Qg 1 right, 11 wrong.
  - Mechanism: the answers come from its "LoFTR >= 30 inliers around the fused peak" step, with L1 never picked. That floor of 30 was set for the production matcher (bars 27 / 35). Our brute-force matcher makes about 4x the inliers at equal quality (our bars are 145 / 188), so 30 is far too low here.
  - The scaled floor of 124 was already tested on 18 Nov (best_fmq124: 0.7656, 2 wrong), and it also loses.
  - On their own weaker chain (S about 0.720) the fallback adds +0.023; our chain alone is already 0.775.
- **Decision: none of the five passes the rule. The current best stays unchanged.**

## FoggyMIND Qg on the frames our best scores below 10, floor scaled to our matcher (rule fixed before the run, 18 Nov)
- Frames: the 239 frames best_newdev scored below 10 (6, 3 or no answer). Chosen with truth, so this is a diagnostic of FoggyMIND's precision on our weak frames, not a deployable selection.
- Run: fine_mode Qg alone on those frames (coarse runs again; no chain). The LoFTR answer, its inliers and the fused peak (as aircraft points) are logged at every count.
- Floor for our matcher: their 30 x (our bar 145 / their bar 27) = **161**; early exit 60 x 145/27 = **322**, the same scaling as our own bars. Other floors are shown for information only.
- Scored: (a) Qg's points on these frames against ours; (b) the deployable use, Qg only where our chain gave no answer, at floor 161.
### Result (all 500 frames run with Qg, floor 0 + logging; scored at any floor)

| use of Qg (our matcher, early exit 322) | floor | accuracy | answered | wrong | Qg better / worse than ours |
|---|---|---|---|---|---|
| only on the 239 frames we scored < 10 (picked with truth: NOT deployable) | 161 | 0.7894 | — | 0 | 43 / 16 |
| same, the production floor | 30 | 0.7268 | — | 18 | 48 / 25 |
| **replaces our answer on every frame (fair test)** | **161** | **0.7582** | 468 | 0 | 43 / 46 |
| replaces our answer on every frame | 100 | 0.7670 | 474 | 0 | 46 / 41 |
| fallback on our 16 unanswered frames | 161 | 0.7716 (no change: 0 answered) | — | 0 | — |
| fallback on our 16 unanswered frames | 30 | 0.7174 | — | 14 | — |
| ours (best_newdev) | — | 0.7716 | 484 | 0 | — |

- The scaled floor (161) removes every wrong answer: 18 at the production floor of 30, 0 at 161.
- The gain on the below-10 frames is a selection effect. Qg wins on 43 of our weak frames but loses on 46 frames where we scored 10. Run on every frame, it is below ours at every floor (0.7582 at the rule, 0.7670 at 100).
- As a fallback at 161 it answers none of our 16 unanswered frames: their LoFTR counts stay under 161 and the CFOG and MIND peaks do not agree. At 30 it answers them, mostly wrong.
- **Decision: no use of FoggyMIND Qg beats our best on this set.** It stays out.

## Bigger rank-1 map tile (not window), with / without looks (rule fixed before the runs, 19 Nov)
- `rank1_tile_pad`: the rank-1 candidate's map crop is tp x larger (same centre, same gsd; normally 256 m + the frame footprint). Matching windows unchanged, so a larger tile means more windows.
- Arms: tp 1.5 (looks on); tp 1.5 looks off; tp 2.0 looks off.
- Rule as before: >= +0.010 over the baseline mean 0.7747, 0 wrong answers.
### Result (500/500 frames each, 0 error lines)

| arm | accuracy | answered | wrong | <350 / 350-1000 / >=1000 m | vs baseline mean (paired) | median s |
|---|---|---|---|---|---|---|
| baseline (4 runs) | 0.7716-0.7772 | 482-484 | 0 | 0.81 / 0.86 / 0.66-0.68 | — | 2.0 |
| looks off (earlier) | 0.7738 | 484 | 0 | 0.811 / 0.849 / 0.677 | -0.0008 | 2.1 |
| tile pad 1.5, looks on | 0.7782 | 483 | 0 | 0.810 / 0.864 / 0.675 | +0.0036 (31 better / 30 worse) | 2.4 |
| tile pad 1.5, looks off | 0.7668 | 481 | 0 | 0.816 / 0.836 / 0.669 | -0.0078 | 2.5 |
| tile pad 2.0, looks off | 0.7602 | 475 | 0 | 0.805 / 0.856 / 0.640 | -0.0144 | 2.8 |

- Context: retrieval's rank 1 is a median 10 / 19 / 64 m from the truth (<350 / 350-1000 / >=1000 m). When it is wrong it is usually more than 1 km off (21 % of frames above 1 km), out of reach of any tile padding.
- A bigger rank-1 tile does not replace the looks. Without the looks it loses, and more so as the tile grows. A bigger tile means more windows and more chances for a weaker or wrong window to set the inlier count, at the same bar. With the looks it is within noise (+0.0036 < +0.010).
- **Decision: keep the looks; no tile padding. The current best is unchanged.**

## LoFTR + SP+LG ensemble (user request 19 Nov; downloads approved; rules fixed before the runs)
- SP+LG = MINIMA's cross-modal LightGlue (`minima_lightglue.pth`, 47,484,144 B, sha256 bd981be2f5e8cdab, from github.com/LSXI7/storage releases) on stock SuperPoint (cvg/LightGlue package + its stock weights). Settings as MINIMA `load_sp_lg`: 2,048 keypoints, threshold 0.0005, NMS 4, filter 0.1. Load check: only the non-trained buffer `confidence_thresholds` is missing.
- **Arm 1, pool:** per window, LoFTR matches + SP+LG matches in one RANSAC (8 px), same bars 145 / 188 / 188 / 322. Each candidate also logs SP+LG's own best-window inliers and position.
- **Arm 2, fallback:** LoFTR chain as shipped; on a frame it leaves unanswered, the chain runs again with SP+LG alone, at bars scaled by the truth-free impostor ratio.
  - Bar = 145 x T_S / T_L. T is the 99th percentile of inliers on impostor windows, i.e. candidates more than 1 km from a confident answer (>= 322 inliers), from arm 1's logs. No ground truth is used.
  - Fallback / centre / early exit are scaled from that bar as ours are (x188/145, x322/145).
- Rule: >= +0.010 over the baseline mean 0.7747, 0 wrong answers.
