# End-term best (1 Dec 2026): `endterm_best.json`

Our current best `g20_tiltsel_hs_f150_s1500` + per-frame reset + the MVP_Orin abstention preset + coarse adapter W (on by request; **it failed its rule: dev2 + d1 pooled +0.0057 [-0.0038, +0.0188]**). d1 0.9412, dev2 0.8730 on Modal L4 (paired; not comparable with the PARAM numbers below). The abstention preset also failed its rule (pooled −0.0039 [−0.0103, +0.0029]): about neutral on accuracy, but it makes the fine stage 1.6–1.8× slower, and the loss is mostly deadline misses; `endterm_ours_no_abstention.json` (neither addition: dev2 0.8786, d1 0.9320) is as accurate and faster. Everything: `ENDTERM_BEST.md`. The rest of this file is the 23 Nov record.

---

# Branch `current-best-1123`: g20_tiltsel

| Set | Score | Wrong | 95 % cluster CI vs previous best (gate20) |
|---|---|---|---|
| d1 (500, `sets/d1raw`, `--prior-sc`) | **0.9388** | 1 | +0.0096 [+0.0009, +0.0164] |
| dev2 (500, simulated 5 km prior) | **0.8798** | 0 | +0.0334 [+0.0183, +0.0541] |
| dev2 impostor (`--negative`) | 3 / 500 false accepts | | unchanged |

- Engine: `current_best/engine` = `audit-final-1119` @ 6199946 + `ops/tiltpf_patch.py` + `ops/demselect_patch.py` applied (`fine_bs/nadir/ir_engine.py`, sha256 b1674220b2af…, identical to the scored PARAM copy `audit_1121/engine_tiltpf2`). All new switches default off.
- Arms: `current_best/engine/tools/param/arms/g20_tiltsel_{d1,dev2}.json` (they differ only in `dem_dir`; paths are PARAM paths).
- Matcher: s250 (`minima_loftr_ft_s250.ckpt`, sha256 ea5c4b0541d8d364), not in git.
- Records: `docs/audit-1123/` (AUDIT_1123.md, STAGE1_REPORT.md, scripts). dev2 is partly in-sample for the pose layer; see AUDIT_1123.md.

---

# Current best: the single source of truth (updated 23 Nov 2026)

**User decisions:**
- 17 Nov: the reference "best" is the best-scoring configuration that runs on the pipeline with data following the problem-statement constraints, i.e. THIS file. A variable canvas size is fine (TensorRT dynamic shapes are work to do, not a blocker).
- 21 Nov: d1 and dev2 (the organisers' sets, 500 frames each) are **evaluation only**: nothing is tuned or chosen on them; the pipeline must be general. Matcher stays **s250** for now (the adapter soup failed its own-dev screen narrowly).
- 21 Nov: this file now holds the **new pose base** = the audit's final arm + gated terrain height.
- 23 Nov 18:25: **replaced by g20_tiltsel** = the fix below + `image_tilt_dem_select` (the 3D tilt is used only when the terrain explains the image at least as well as a plane; the unguarded version lost -0.063 on the DEM-mismatch stress set). Live: d1 **0.9388** (+0.0096 [+0.0009, +0.0164]), dev2 **0.8798** (+0.0334 [+0.0183, +0.0541]), impostor 3 / 500; every stress set passes. Engine `audit_1121/engine_tiltpf2` (+ `ops/demselect_patch.py`), arms `g20_tiltsel`.
- 23 Nov (earlier, superseded): adopted the image-tilt fix from AUDIT_1123: the tilt PnP keeps the GLO-30 heights whatever the relief (`image_tilt_dem_nogate`; the 20 m gate stays for the height) and the image tilt is fused with a **per-frame weight** from its own PnP covariance (`image_tilt_weight_frame`). Live: d1 +0.0112 [+0.0035, +0.0173], dev2 +0.0368 [+0.0219, +0.0574], impostor 3 / 500 unchanged.

## Configuration
| | |
|---|---|
| engine | audit branch `audit-final-1119` @ **21c72f4** (`~/Desktop/Nadir-audit/current_best/engine`; PARAM copy `/scratch/yashm.iitp/audit_1121/engine_g1`) |
| arm | `lap_final13_g3` + `fine_over.dem_gate_m = 20` + `image_tilt_dem_nogate` + `image_tilt_weight_frame` {bands 350/1000/1500, s_imu 1.70/0.77/0.75/0.89, cal 94.70/15.36/5.406/5.736} + `image_tilt_dem_select` (PARAM arms: `audit_1121/arms_d1/g20_tiltsel.json`, `arms_dev2/g20_tiltsel.json`; engine `audit_1121/engine_tiltpf2` = engine_g1 + `ops/tiltpf_patch.py` + `ops/demselect_patch.py`) |
| matcher | s250 (`full_v/weights/minima_loftr_ft_s250.ckpt`, sha256 ea5c4b0541d8d364), true brute force (`NADIR_COARSE_ONLY=1`, `NADIR_RANSAC_PX=8`, seeded RANSAC), `match_canvas: fit` (the final camera's canvases are <= 640 x 640: always the true brute-force path) |
| bars | accept 145, fallback / centre 188, early exit 322 |
| pose layer | WMM declination; no BoQ / MegaLoc banks; roll-detrended compass guard (7 deg, slope -0.16, 30 deg bank gate); height fallbacks (scale consistency 0.2, take-off check 30 m); image-tilt fusion (refined + DEM-height PnP, quality filter 60 %, weight 0.25, gate 3 deg); **GLO-30 terrain height gated at 20 m** (fixed a priori: below 20 m the surface model's "relief" is buildings / canopy / noise) |
| run settings | CUDA graphs off, corr_batch 2, fft_cache off (memory), budget 27 s |

## Numbers (PARAM A100; d1 = `sets/d1raw` with its stored 5 km prior `--prior-sc`; dev2 = simulated 5 km prior, its CSV has no prior)
| | d1 (500) | dev2 (500) | hills sim (120, +-80 m) |
|---|---|---|---|
| previous best (`lap_best` = s250 bf fit + bars) | 0.9264, 0 wrong | 0.7812, 0 wrong | (0.7050 without terrain height) |
| audit final arm (`lap_final13_g3`) | 0.9184, 1 wrong | 0.8358, 1 wrong | 0.8242 |
| final arm + gate 20 m (previous best) | 0.9292, 1 wrong | 0.8464, 0 wrong | 0.8208 |
| + 3D tilt without gate + per-frame tilt weight (g20_tiltpf; failed the DEM-mismatch stress set) | 0.9404, 1 wrong | 0.8832, 0 wrong | 0.8558 (120-frame stress hills) |
| **current best: g20_tiltsel (+ DEM-vs-plane selection, 23 Nov 18:25)** | **0.9388, 1 wrong** | **0.8798, 0 wrong** | 0.8492 (120-frame stress hills; gate20 0.8208 on the same frames) |
The d1 wrong answer is the last-answer rule at z_sweep exactly 6.00 (fragile; threshold not touched). Impostor false-accept rate on dev2 (23 Nov arm: 3 / 500 + 21 leaks, identical to the previous base) (`--negative`, search centre 5.5-7.5 km from the truth, 500 frames, PARAM, 6 parallel parts): **3 false accepts (0.60 %)** (one each in < 350 m, 350-1,000 m, > 1.5 km) + 21 leaks within 8 sigma; 0 tracebacks. Reference for every later adoption (audit laptop: final arm 3 / 500, old current best 6 / 500).

## Earlier own-dev reference (4,010-frame proxy dev: HyTES / P4 / Thermal-UAV; mixed matcher path)
dev 0.8553, impostor false accepts 271 (dev_best105 / imp_best105_all), d1raw 0.9264. Superseded as "best" by the line above; kept for the matcher experiments, which still screen on this proxy dev (true brute force: three-way 21 Nov).

## Caveats
1. **Not deployable as is:** no Orin timing; TensorRT backbone plan fixed at 640 x 480 while dev2 canvases reach 640 x 640; storage at 100 x 100 km over the 512 GB SSD; nothing ported to the product repo (later in PLAN_V4: O1-O4).
2. dev2 numbers from PARAM differ slightly from the laptop's (0.8444 laptop vs 0.8358 PARAM for the audit final arm): comparisons are always paired on one machine.
3. Organiser question open: same airframe as dev2? (a mount calibration would add ~+0.07 on the same airframe only).

## Where the evidence lives
- `STAGE1_REPORT.md` (fine-matcher results in order), `~/Desktop/Ideaforge/final-audit-2026-11-19/STATUS.md` (pose / d1 / dev2 results), `PLAN_V4.md` (plan and rules).
- PARAM runs: `/scratch/yashm.iitp/audit_1121/runs/{d1,dev2}_*` (merge parts with `runparts.py`, score with `score.py`).
