# DEM integration: checks and end-to-end result (30 Nov 2026)

Branch `dem-integration` (MVP_Orin, from `mvp_endterm`). Code and procedure: `current_best/engine/DEM_HOWTO.md`. Local data:
`C:\Users\Ansh Sharma\data_untrusted\dem_glo30\` (tiles, geoid), `dem_built\<site>\` (per-site `dem.tif` + `dem.json`), outputs in `runs/`.

Regenerate: `prep.py` (fetch + build + check 1), `check2_auto.py`, `check3_anchor.py`, `mk_runs.py`, `run.ps1`, `report.py`.

## 1. Datum and height agreement (no inference, 7,000+ frames)

`check1.txt`. `AGL_dem = alt + take-off − DEM(truth)`, against the benchmark's `agl_m`.

| site | frames | GLO-30 − benchmark ground (m, 5/50/95 %) | \|ln(alt/agl)\| 50/90 % | \|ln(AGL_dem/agl)\| 50/90 % |
|---|---|---|---|---|
| AlisoCanyonNHigh | 1198 | 21 / 30 / 45 | — (alt = AGL in this set) | 0.056 / 0.074 |
| GrandBlanco | 1172 | 15 / 20 / 23 | 0.153 / 0.379 | 0.042 / 0.048 |
| LaPlata_a | 1170 | 16 / 19 / 22 | 0.164 / 0.405 | 0.041 / 0.046 |
| LaPlata_b | 1648 | 16 / 17 / 19 | 0.030 / 0.068 | 0.033 / 0.036 |
| NSanJacinto | 1199 | 22 / 30 / 39 | 0.168 / 0.576 | 0.071 / 0.088 |
| TargetArea4 | 519 | 14 / 19 / 22 | 0.078 / 0.195 | 0.043 / 0.050 |
| d1 | 500 | — | — | take-off 4 m vs GLO-30 5–15 m under the frames |

The GLO-30 offset is a constant per site and equals −N (EGM96) within 2–4 m: the HyTES rows carry **ellipsoidal** take-off elevations, the
organiser rows (d1, dev2 = 191 m) carry **mean-sea-level** ones, as the schema says. After the conversion the DEM recovers the height almost
exactly on these benchmarks (0.4–1.1 % median, 0.4–1.0 % p90) against 3–17 % median / 7–58 % p90 for `alt`.

## 2. `takeoff_datum: auto` is inconclusive (negative result)

`check2.txt`, 120 frames per set. `auto` chose orthometric on **840 of 840** frames: the relief within 10 km of the prior (260–2,057 m on
these sets) always exceeds |N| (20–35 m), so both readings fit. Correct on d1, 20–35 m wrong on HyTES. It is a safety net for flat or coastal
terrain only; the default stays `orthometric`.

## 3. The missing-anchor fallback (prior-centre anchor) fails

`check3.txt`, 150 frames per set. If the row had no take-off elevation, the natural substitute is to anchor at the ground under the search
centre. Median / p90 |ln(AGL/true)|:

| site | `AGL = alt` | prior-centre anchor |
|---|---|---|
| AlisoCanyonNHigh | 0.237 / 0.779 | 0.264 / 0.754 |
| GrandBlanco | 0.137 / 0.368 | 0.151 / 0.401 |
| LaPlata_a | 0.160 / 0.359 | 0.175 / 0.440 |
| LaPlata_b | 0.026 / 0.061 | 0.077 / 0.192 |
| NSanJacinto | 0.194 / 0.545 | 0.305 / 1.202 |
| TargetArea4 | 0.063 / 0.186 | 0.087 / 0.183 |

Worse on 6 of 6: the prior is up to 5 km away and the relief across that distance is as large as the error being removed. The option is not
shipped. Without the take-off elevation column the DEM can still serve the tilt step (which uses only height *differences*), nothing else.

## 4. End-to-end (paired arms, one process per set)

`dem_e2e.py`, `report.py`. Arms, same row, same prior, same frames:

- **P** — DEM off (the `g20_best_nodem` fine settings), `alt` = the supplied above-take-off height: what ships today without a DEM.
- **D** — DEM on (`g20_best` fine settings: per-candidate crop scale, matched-ground ray height, DEM tilt), same row.
- **DA** — D plus `dem_agl` (the coarse frame's height from the DEM at the search centre). Off in every shipped arm.
- **T** — DEM off, `alt` = the benchmark's height above ground. Reference only, not a contest input.

6 HyTES real-error sites (14 frames each, 5th–95th percentile of the real error 8–50 %), d1 (20 frames, organiser data, hilly coast).
Frames: file-name hash order, salt `dem1`; prior displaced up to 5 km by file-name hash; scored answer = last message within 27 s; sigma from
the supplied `alt`. Intervals: site-cluster bootstrap (HyTES) / frame bootstrap (d1).

Points per frame (answered 0, far −20):

| set | n | P | D | DA | T | far P/D/DA/T | answered P/D/DA/T |
|---|---|---|---|---|---|---|---|
| HyTES, all | 84 | 7.69 | 8.13 | **8.58** | 9.14 | 1 / 2 / **0** / 0 | 77 / 83 / 81 / 84 |
| HyTES, \|ln alt/agl\| < 0.10 | 38 | 8.71 | 8.92 | 8.89 | 9.11 | 0 / 0 / 0 / 0 | 38 / 38 / 38 / 38 |
| HyTES, 0.10–0.30 | 30 | 8.73 | 9.33 | 8.53 | 9.60 | 0 / 0 / 0 / 0 | 30 / 30 / 28 / 30 |
| HyTES, ≥ 0.30 | 16 | 3.31 | 4.00 | **7.94** | 8.38 | 1 / 2 / 0 / 0 | 9 / 15 / 15 / 16 |
| d1 (organiser, hilly coast) | 20 | 9.20 | 9.40 | 8.90 | — | 0 / 0 / 0 / — | 20 / 20 / 19 / — |

Paired differences (points/frame):

| contrast | HyTES (site-cluster bootstrap) | d1 (frame bootstrap) |
|---|---|---|
| D − P | +0.44 [−0.38, +1.20]; 14 better / 7 worse | +0.20 [+0.00, +0.60]; 1 / 0 |
| DA − P | +0.89 [−0.12, +2.23]; 15 / 8 | −0.30 [−1.50, +0.60]; 1 / 1 |
| DA − D | +0.45 [−0.81, +2.36]; 7 / 7 | −0.50 [−1.70, +0.40]; 1 / 2 |
| D − T | −1.01 [−2.63, −0.14] | — |
| P − T | −1.45 [−2.48, −0.55] | — |

Per site (P / D / DA / T): AlisoCanyonNHigh 4.14 / 6.07 / 5.79 / 6.29; GrandBlanco 6.14 / 5.00 / 10.00 / 10.00;
LaPlata_a 8.14 / 8.86 / 8.57 / 8.86; LaPlata_b 9.71 / 9.71 / 9.43 / 10.00; NSanJacinto 8.29 / 9.43 / 8.00 / 9.71;
TargetArea4 9.71 / 9.71 / 9.71 / 10.00. Seconds, HyTES: p50 6.5 / 6.2 / 5.8 / 5.2, p95 26.7 / 24.9 / 17.4 / 10.1;
late cells 2 / 0 / 0 / 0. Internal errors: none.

### How to read this

- **The mechanism works and the direction is consistent, but the size is not established at this sample.** D closes ~30 % of the gap to the
  true-height reference (P − T = −1.45, D − T = −1.01) and DA ~60 %, yet both confidence intervals include zero at 6 site clusters.
- **The gain sits where the height error is**, as it should: frames within 10 % barely move (+0.2), frames at 10–30 % gain ~0.6, frames beyond
  30 % gain 0.7 for D and **4.6** for DA (3.31 → 7.94 against the true-height 8.38). That bucket is also where P loses frames outright
  (9 of 16 answered).
- **Most of DA's headline is a single site.** DA − D is positive only on GrandBlanco (+5.00, where it removes two far answers); it is negative
  on AlisoCanyon (−0.28), LaPlata_a (−0.29), LaPlata_b (−0.28), NSanJacinto (−1.43) and d1 (−0.50). Treat the coarse-stage correction as
  promising, not established.
- **Fine-stage only (D) adds a far answer** (GrandBlanco 1 → 2): a corrected candidate can win where the uncorrected one did not, and in that
  case it was the wrong place. DA has 0 far answers against P's 1 — the one safety argument for correcting the frame height before the search.
- **Time does not get worse.** DA's p95 is 17.4 s against P's 26.7 s and the late count falls 2 → 0: at the right height, fewer fallback stages
  are needed.
- **d1 is the organiser's own data** and moves +0.20 with D, −0.30 with DA, on 20 frames: no harm, nothing established.
- **Not comparable** with `results/2026-11-24_g20/README.md` (DEM on: +0.034 dev2, +0.008 d1): different sets, arms, matcher settings and
  sample sizes. Same order of magnitude.

**Superseded by §6** (same protocol, 195 frames; the 84 here are a prefix of it).

## 6. End-to-end at 195 frames (30 Nov – 1 Dec)

Same protocol and arms as §4, extended to 25 frames per HyTES site (AlisoCanyonNHigh 45) and 25 d1 frames; the §4 frames are a prefix of the
hash order, so they are included. `report.py`.

| set | n | P | D | DA | T | far P/D/DA/T | answered | late |
|---|---|---|---|---|---|---|---|---|
| HyTES, all | 170 | 7.39 | **8.09** | 8.12 | 8.51 | 1 / 2 / 0 / 0 | 155 / 167 / 161 / 170 | 5 / 4 / 2 / 0 |
| \|ln alt/agl\| < 0.10 | 80 | 8.44 | 8.88 | 8.76 | 8.76 | 0 / 0 / 0 / 0 | | |
| 0.10–0.30 | 58 | 8.00 | 8.53 | 7.90 | 8.67 | 0 / 0 / 0 / 0 | | |
| ≥ 0.30 | 32 | 3.69 | 5.34 | 6.91 | 7.56 | 1 / 2 / 0 / 0 | 17 / 29 / 28 / 32 | |
| d1 | 25 | 9.36 | 9.52 | 8.72 | — | 0 / 0 / 0 | 25 / 25 / 23 | 0 |

Paired (HyTES, site-cluster bootstrap): D − P **+0.70 [−0.16, +1.40]**, 33 better / 11 worse; DA − P +0.72 [−0.06, +1.36]; DA − D
+0.02 [−0.85, +1.00], 12 / 16; D − T −0.41 [−1.43, +0.13]; P − T −1.11 [−1.71, −0.46]. d1: D − P +0.16 [+0.00, +0.48]; DA − D −0.80
[−2.08, +0.16]. Per site (P / D / DA / T): AlisoCanyonNHigh 3.78 / 5.60 / 5.47 / 5.33; GrandBlanco 7.68 / 7.20 / 9.60 / 10.00;
LaPlata_a 8.64 / 8.88 / 8.88 / 9.04; LaPlata_b 9.84 / 9.68 / 9.68 / 10.00; NSanJacinto 7.48 / 9.36 / 7.52 / 9.20; TargetArea4
9.84 / 9.84 / 9.68 / 10.00. HyTES seconds p95 26.9 / 25.5 / 26.1 / 15.1.

**Residual scale of the accepted fit** (strongest gated candidate, `h_scale`; 86 HyTES frames with candidate logs, answers scoring > 0):
on frames with ≥ 10 % height error, median |ln h_scale| 0.212 (P) → **0.020** (D), p90 0.461 → 0.070, share > 0.2 57 % → 0 %; under 10 %
error 0.037 → 0.013. The DEM height is confirmed independently by the image. D's two far answers predate candidate logging, so whether
a scale veto would catch them is not measured.

Reading: **D (fine-stage DEM) is the configuration**; it gains in every error band, including < 10 %, and on d1. **DA is dropped**
`[DECISION 2026-12-01]`: it adds nothing over D overall, loses on 0.10–0.30 (−0.63), NSanJacinto and d1, and wins only beyond 30 %.

## 7. Phase 2: knob ablation, and why the D far answers are not the method (1 Dec)

`dem_e2e2.py`, `report2.py`, `spec2.json`. 71 frames: the phase-1 frames with ≥ 10 % height error, 12 per site (TargetArea4 10,
LaPlata_b 1), plus 12 d1. Arms **G10** (`dem_min_change` 0.10: keep `alt` if the DEM moves the height by < 10 %) and **F**
(`dem_footprint_mean`). Noise control **D2** = D re-run unchanged on the same frames (`spec2d.json`, tag `e2e2d`).

| 59 HyTES frames | D (phase 1) | D2 (re-run) | G10 | F |
|---|---|---|---|---|
| points/frame | 7.58 | **8.81** | 8.75 | 8.69 |
| far | 2 | 0 | 0 | 0 |
| frames changed vs D2 | 4 | — | 1 | 6 |

d1 (12): 9.00 in every arm; F changes 2 frames (±4). **Neither knob changes anything beyond run-to-run noise; both stay off.**
The apparent +1.1 of G10/F against phase-1 D is entirely the re-run (D2 moves the same 4 frames the same way).

D's two GrandBlanco far answers (`2015_04_21_190810…`) are **timing artefacts**: both left at 24.6–25.0 s through `corro_safe`; re-run,
one answers +10 in 4.9 s. That batch ran 19:24–19:35, minutes before the `nvlddmkm` fault (§5, events from 19:39:57), and the laptop GPU's
speed is known to flip ~2x. So "D adds a far answer" in §4/§6 is not established as a method effect, and comparisons that hinge on 1–2 far
answers or late frames need a same-session re-run. Laptop only; Orin timing remains untested.

## 5. Integrity

- **Driver failure, 30 Nov 19:39:56–19:42:57**: Windows `System` log, `nvlddmkm` event 13, several hundred entries; a further burst at
  19:14:20–31 during warm-up. One frame stalled 842 s (arm P, LaPlata_a `…r2_044`), its answers no longer trustworthy, and the process died
  silently after the 10th frame of that set (9 of 14 records, no traceback). All of that site's records were moved to
  `runs/INVALID_e2e_LaPlata_a_driverreset.jsonl` and the site re-ran from scratch. The other six sets showed no frame over 60 s.
- The harness writes one JSON line per frame per arm and resumes from the file; a re-run therefore repeats only the discarded frames.
- Not measured here: Orin timing or memory, `serve`, the W adapter + DEM combination on CUDA, and any set with the take-off column absent.
