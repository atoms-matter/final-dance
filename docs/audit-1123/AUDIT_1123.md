# Dataset audit and "why nothing beats s250" (23 Nov 2026)

Measurement and analysis only: nothing was fetched and nothing was trained. Every number below was measured in this pass from the source files on PARAM. Nothing is copied from our notes.
- Scripts: `ft_code/audit_data/`
- Outputs: PARAM `hif_fine_v1/audit_data_1123/` (inventory.txt, maps_audit.txt, img_stats.csv, relief.csv, loss_d12.txt, nomatch_{d1,dev2}.jpg).

## Part 1: datasets

### 1.1 What each dataset is (from its source code, metadata and README)

| Dataset | What it really is | Query side (ours vs measured) | Map side | Truth |
|---|---|---|---|---|
| **dev2** (500) | Organisers' final camera, Thar desert (27.08 N 71.48 E), 101-2,017 m | Real 16-bit (about 10 bits used), fx 202.4, k1 -0.278. Roll p90 15 deg: not stabilised. A fixed dark obstruction appears in the bottom-right corner of every frame. | **Real Cartosat-3 PAN 0.28 m**, orthorectified, 16 Mar 2024, 20 x 21 km scene. The pipeline uses a 0.5 m uint8 resample (33.8 x 52 km mosaic). | Organisers' GPS |
| **d1** (500) | Organisers' set, 19.13 N 73.08 E (near Mumbai), 100-351 m | Real 16-bit, fx 200.27, k1 -0.257 (a slightly different camera instance from dev2) | Cartosat-derived 0.5 m uint8 mosaic of two scenes (268234921 / 268234931). The raw scenes are **no longer on PARAM**; only the derived ref.tif and its JSON remain. | Organisers' GPS |
| **HyTES 128k** (`ideaforge_hytes_finetune`; hif_merged, hif_fine_v1, Merged-Split hif are its subsets) | Airborne HyTES L1/L2 imagery (2-7 km flight) re-simulated as a 7.5-13.5 um flat-band Boson-like 320x256 frame | Synthetic. Physics: L2 temperature and emissivity, an atmosphere re-simulated for the drone height, about 40 % of the band modelled. Geometry: ray-cast through the d1 lens onto the HyTES terrain, so relief parallax is **present**. Sensor: pedestal, column and row patterns and vignette fitted to **d1's 500 frames** (`sensor_model.json`, `camera_dev.json`), not to dev2. | NAIP 1-2 m 4-band (uint8) or Sentinel-2 10 m (uint16), converted to pan with Cartosat bandwidth weights. Multispectral stand-ins, not PAN. | HyTES geolocation + per-segment CFOG shift. Stage-0: 39,999 verified (0.35 px), 35,359 line, 1,460 outlier, 51,639 none. |
| **hif_best** (9,476, 827 lines) | New HyTES renders, same pipeline | Synthetic, as above | Only 44 lines have a map | As HyTES |
| **Thermal-UAV** (11,890, NUDT Changsha) | Real DJI M4T thermal, 159-330 m, day 5,749 / night 6,141 | **8-bit AGC'd** (256 levels; 15-16 "bits" only because of the x257 copy), 1280x1024, no vignetting, low FPN | 0.3 m RGB ortho, 3-band pan (70R + 60G + 70B) | Labels from matcher fusion; CFOG check: median 2.2 m |
| **boson_real** (37,504) | Real FLIR Boson, one UAE desert strip, 155-290 m, "night" per the README (no timestamp checked) | **8-bit after a 1-99 % stretch + CLAHE** (gradient 0.69, the highest of all sets), no vignetting | v3 ortho 1 m with a **modelled** NIR band, fake pan | v3 label_err 2 m; CFOG: 6,943 / 27,532 checked |
| **P4** (val300 in own dev, test300) | **SYNTHETIC**: fake thermal from NAIP 2021 optical by a hand-written rule (class temperatures, day / night 50/50), rendered through a 3DEP lidar DSM. Longmont CO, 100-3,000 m. | 16-bit, about 13 bits used, f = 155 px (**not** the contest camera), no FPN, vignette ratio about 1.0 | NAIP 2017 degraded, 1.5 m RGB | Exact (rendered) |
| **Own dev** (16 sets, 4,010 frames) | 14 HyTES pipeline sets + P4_val300 + tuav_val | As each source | Each HyTES set has its own map: 1-10 m pan of NAIP / S2 | stage0 truth_fix |
| **Screening subset** (1,594) | HyTES 799 / P4 196 / city1 199 / v5c7 400 | | | |
| **Dev pair set** (3,000) | HyTES stage-0 dev clusters only | Synthetic | NAIP / S2 | Verified labels |

### 1.2 Coverage, measured

- **Height:**
  - dev2 tops out at **2,017 m**; no real frame of the final camera exists above that.
  - d1 is at most 351 m.
  - All real thermal from other sensors (Thermal-UAV, boson) is at most 330 m.
  - Above 350 m, only synthetic data exists (HyTES, P4).
- **Day / night**, from each source's own time field:
  - HyTES has **no night frame at all**: 94,804 day and 33,653 with no time, 0 night.
  - Night exists only in Thermal-UAV (real, at most 330 m, another sensor), boson (real, at most 290 m, another sensor, unverified) and P4 (rule-based synthetic).
  - d1 and dev2 have no time field.
- **Relief**: footprint relief p95-p5 from a DEM that already exists on PARAM.
  - dev2: median 10 m, p90 19 m, relief/height 1 %.
  - d1: median 3 m, p90 5 m.
  - boson: 7 / 14 m.
  - So **every real set is flat**.
  - HyTES is mixed: sampled stage-0 frames range from flat to 600 m relief, and hif_best above 1.5 km has a median of 180-400 m.
  - Thermal-UAV and P4 have no DEM on PARAM.
  - Caveat: only about 300 HyTES frames could be joined to their mosaic, so the HyTES numbers are indicative.
- **Region**: real data comes from Rajasthan, Maharashtra, Changsha and the UAE. HyTES covers US, South African and European sites.

### 1.3 Image statistics against the real final camera (dev2)

Medians per height band; `img_stats.csv` has the per-frame values.

| | gradient (sharpness) | column FPN | vignette (corner / centre) | spectral slope | grey levels used |
|---|---|---|---|---|---|
| **dev2** < 350 m | 0.205 | **0.206** | 0.65 | -2.45 | ~1,200 (10 bits) |
| dev2 350-1,000 m | 0.179 | 0.203 | 0.60 | -2.16 | ~1,000 |
| dev2 1,000-1,500 m | **0.116** | 0.197 | 0.60 | -2.39 | ~930 |
| dev2 1,500-2,017 m | **0.114-0.116** | 0.21 | 0.47-0.54 | -2.5 | 1,800-2,000 |
| d1 | 0.33-0.43 | 0.16-0.18 | 0.47-0.53 | -2.5 to -2.8 | 1,300-1,500 |
| HyTES 128k (all bands) | 0.20-0.40 | 0.10 | 0.49-0.77 | -2.6 to -3.6 | ~1,000-1,400 |
| Own-dev HyTES sets | 0.11-0.29 | 0.07-0.10 | 0.6-1.7 | -2.5 to -4.5 | 1,000-3,100 |
| Thermal-UAV | 0.37-0.40 | 0.10-0.12 | ~1.0 | -2.7 to -2.9 | **256 (8-bit)** |
| boson | **0.69** (CLAHE) | 0.076 | ~0.97 | -3.0 | **256 (8-bit)** |
| P4 | 0.42-0.52 | 0.09-0.11 | ~1.0 | -1.7 to -2.6 | 8,500-11,000 |

What this shows:
- **dev2 above 1 km is about 2-3x less sharp** than any training source at the same height.
- **dev2 has about 2x the column fixed-pattern noise** of the HyTES renders, whose sensor model came from d1, not dev2.
- dev2 has strong vignetting. Thermal-UAV, boson and P4 have none.
- In every high frame, dev2 has a fixed airframe obstruction in the bottom-right corner (seen on the sheets). No training data has one.

**What is NOT measured in this pass:** polarity (thermal-vs-map sign) per dataset, and the day/night status of d1 and dev2.

### 1.4 Leakage (checked at the source)

- **s250** trained on Thermal-UAV city2-7 and village2-5 (`ftlow` frames.csv role train / val).
  - tuav_val's village5 and city7 are in-sample for s250.
  - city1 and village1 are clean.
- **cstk and the other adapters** trained on stage-0 train HyTES plus 391 Thermal-UAV rows from village2/3/4 and city2-6. The 450 in `tuav_labels_clean.csv` include 59 val rows.
- **Own-dev HyTES sets:** every one of their sites is stage-0 dev, including the `mt_train_*` sets: ImperialCA, KirunaSE, mt_train_old_20230622114838 = FerraraIT. So they are clean for every matcher.
- **dev2 is NOT clean for the pose layer.**
  - The audit chose the pose additions on dev2 spatial folds (19-21 Nov); `CURRENT_BEST`'s dev2 0.8464 is partly in-sample.
  - The HyTES sensor model and camera were fitted on d1 frames.
  - `HIF_SENSOR_AUG_*` was fitted to dev2 frames.

### 1.5 Coverage map: what the final test needs vs what we have

| Height | Day, flat, final camera | Night, final camera | Hilly, final camera | Real thermal, other sensor | Synthetic |
|---|---|---|---|---|---|
| 100-350 m | d1 (eval), dev2 (eval) | **none** | **none** | Thermal-UAV day / night, boson night (flat) | HyTES (few), P4 |
| 350-1,000 m | dev2 180 (eval) | **none** | **none** | **none** | HyTES, P4 |
| 1,000-2,000 m | dev2 159 (eval) | **none** | **none** | **none** | HyTES (day), P4 |
| 2,000-3,000 m | dev2 32 frames at 2,000-2,017 m only | **none** | **none** | **none** | HyTES (day), P4 |

- **Map side:** Cartosat PAN only in d1 / dev2 (eval). Every training map is NAIP / S2 / RGB ortho, 0.3-10 m.
- **No trustworthy evaluation exists for:**
  - night with the final camera, at any height;
  - hilly terrain with the final camera;
  - 2-3 km with the final camera.
  - The 1-2 km evidence rests on 159 dev2 frames from one flat desert region, and that set is in-sample for the pose layer.

### 1.6 Corrections to our existing reports

1. **P4 is synthetic** (a hand-written rule on NAIP optical) with the wrong camera (f 155), spread over 100-3,000 m.
   - STAGE0_REPORT ("P4 flies at ~1,000 m") is wrong.
   - So is my 22 Nov summary ("P4 = real camera at ~1,000 m, the best proxy for dev2's high band"). P4 is not a real-camera proxy.
2. **dev2 has no frames above 2,017 m.** Band labels such as "1500-3100" overstate what was tested.
3. **HyTES training data contains no night frames.**
4. **The HyTES sensor model was fitted to d1, not dev2**; the dev2 camera differs (fx 202.4, k1 -0.278).
5. **dev2 is in-sample for the pose layer** (19-21 Nov choices), so CURRENT_BEST's dev2 is not a held-out number.
6. **Thermal-UAV and boson are 8-bit, AGC'd / CLAHE'd copies.** They are real sensors but not the final camera's 16-bit signal chain.
7. **d1's raw Cartosat scenes are no longer on PARAM.**

## Part 2: why nothing beats s250

### 2.1 Headroom: loss breakdown of the current best (`loss_d12.txt`)

Loss per frame = 10 - points.

| Set / band | Accuracy | Position loss (found, 1-4 sigma) | No answer | Wrong / far | No-answer frames with truth in coarse top-30 |
|---|---|---|---|---|---|
| dev2 < 350 m | 0.824 | **0.176** | 0 | 0 | |
| dev2 350-1,000 | 0.911 | 0.089 | 0 | 0 | |
| dev2 1,000-1,500 | 0.842 | 0.110 | 0.038 | 0.010 | 3 of 4 |
| dev2 1,500-2,017 | 0.751 | **0.181** | 0.069 | 0 | 2 of 6 |
| **dev2 all** | **0.846** | **0.132 (86 % of the loss)** | **0.020** | 0.002 | 5 of 10 |
| d1 all | 0.929 | 0.021 | **0.044** | 0.006 | **16 of 22** |

- **dev2's loss is almost all position, not finding.** Only 10 frames are unanswered, so the matcher-addressable "finding" headroom on dev2 is at most +0.02.
  - The sheet shows those 10 frames are featureless desert at 1-2 km.
  - Several are under cloud or cloud shadow.
  - All have heavy vignetting and the airframe obstruction.
  - At least about 5 look unmatchable in principle.
- **dev2 below 1 km:** answers carry a **systematic offset of +6.9 m east (sd 5.1)** below 350 m, and +5.0 m at 350-1,000 m. With sigma of about 8-9 m, a constant bias pushes many answers past 1 sigma (10 → 6 points).
  - On d1 the offset is -1.0 / +1.8 m.
  - So this is specific to dev2's map or camera installation, either Cartosat orthorectification without GCPs or the boresight.
  - No matcher can remove it, and per-frame rules forbid calibrating it out.
- **dev2 above 1 km:** answer spread is 17-24 m (sd) at a median tilt of 5-10 deg. That is pose and attitude noise, error ≈ height x angle error.
- **d1's loss is finding:** 22 unanswered frames, and 16 of them have the truth inside the coarse top-30.
  - The sheet shows rich texture, but repetitive structures: a highway / railway corridor and dense clutter at 100-130 m.
  - That is ambiguity, not missing information. A matcher can address it, and that is exactly where the adapters gain on d1.

### 2.2 Frame by frame, s250 against the arms (same engine)

| Arm | dev2 delta | dev2 both answered: points up / down | dev2 answers gained / lost | d1 delta | d1 answers gained / lost |
|---|---|---|---|---|---|
| cstk | -0.012 | 33 / 43 | 3 / 3 | +0.010 | 3 / 1 |
| cstk_b100 | -0.009 | 33 / 41 | 3 / 1 | +0.018 | 8 / 1 |
| soup | +0.001 | 35 / 36 | 3 / 2 | +0.018 | **14 / 0** |
| swres1 | +0.002 | 35 / 37 | 3 / 1 | +0.022 | 8 / 0 |
| attn | -0.004 | 36 / 35 | 4 / 2 | +0.022 | 5 / 0 |

- **On dev2 every arm moves about 70 frames** between 10 and 6 points, about equally in both directions. These are position flips at the 1-sigma edge, i.e. noise in the pose output, not finding changes.
  - The answered set barely changes (3-4 gained, 1-3 lost).
  - cstk's above-1-km loss is mostly position precision: 43 down against 33 up.
- **On d1** the arms gain by **answering frames s250 leaves unanswered**: up to 14 gained and 0 lost.
- **Conclusion:** the adapters do improve finding where finding is the loss (d1). dev2 has almost no finding loss left, and what an adapter changes there is position precision.

### 2.3 Measurement

- dev2 cluster CI half-width is about ±0.02-0.03 (cstk [-0.036, +0.008]), and arm deltas are about ±0.01. The smallest detectable effect is about 0.03, which is larger than any realistic matcher gain on dev2.
- Own-dev screen: ±0.012, and it overestimates by about +0.005 (WiSE, CLAHE).
  - One city1 or P4 frame is about 0.005.
  - P4 is synthetic (1.6) and v5c7 is in-sample for s250, so of the "real" own-dev groups only city1 (199 frames, 300 m, Changsha) is real thermal.
- **Pair metric:** HyTES-only. It ranks HyTES pipeline checkpoints (Spearman +0.79) but not real ones (-0.21, Stage 1).
  - Today, boson training *halved* near-miss accepts but *lowered* the pair score, because the test is in-domain for HyTES.
- **Which past "failures" were real** (by these widths):
  - **Real:** softmax impostors (31 vs 3 of 500), E3 MatchAnything, E6 RoMa (7.5 %), E4 tilt.
  - **Within noise:** cstk on dev2 (-0.009, CI includes 0), soup / swres1 (±0.002), item 3 screens (+0.003 to +0.006 against a +0.005 bar), WiSE, L1 / L2.
  - **Unresolved by measurement**, not shown to be losses: the adapters' d1 gains (+0.010 to +0.022, CI above 0 for cstk_b100, on 6 cells).

### 2.4 Objective and co-adaptation

- **Training objective vs scoring:**
  - Training optimises LoFTR's coarse match classification plus fine refinement on synthetic pairs.
  - The pipeline scores accept / reject against inlier bars, then a position that comes from the homography and the pose layer.
  - Nothing in training rewards a precise position under tilt, or separating near-shift look-alikes. That is why the adapters add matches but also add near-miss accepts (0.040-0.052 vs 0.010).
- **Fitted to s250's output:**
  - Bars (145 / 188 / 322) and the image-tilt layer (quality filter 60 %, gate 3 deg, weight 0.25) were set with s250's matches, the tilt layer on dev2 itself.
  - Screens re-tune the bars (0.8-2.0) but not the pose layer.
  - A fair comparison of a new matcher would re-fit the pose-layer thresholds on own data, which today has no real high-altitude frames.

### 2.5 Data

- Above 1 km, the adapters learn a domain unlike dev2:
  - day-only synthetic HyTES;
  - sharper (gradient 0.2-0.4 vs 0.116);
  - weaker column FPN (0.10 vs 0.20);
  - no obstruction;
  - 1-10 m multispectral pan-synthesised maps instead of Cartosat PAN.
- **Why longer training only ties:** more steps on the same synthetic domain fit that domain better, and that domain is not what is scored. dev2's loss is position, not finding.

## Part 3: limits, confidence, and plan (decision rules fixed now; nothing starts without your go-ahead)

### What limits us

| # | Limit | Confidence |
|---|---|---|
| L1 | dev2 / final-camera loss is position (86 %), not finding. The matcher's leverage on it is indirect, through tilt and homography precision. | High: measured on 500 frames |
| L2 | A systematic offset of about +7 m (dev2, below 1 km) costs most of the low-band loss. It is map- or installation-specific, and per-frame rules forbid calibrating it. | High that it exists; unknown whether the final test has it |
| L3 | Above 1 km, position spread of 17-24 m from pose and attitude noise (non-stabilised camera) | Medium-high |
| L4 | No trustworthy evaluation for night, hills or 2-3 km with the final camera; dev2 is in-sample for the pose layer | High |
| L5 | Selection metrics: the pair metric is synthetic-only; screens have ±0.012 noise; dev2's smallest detectable effect is about 0.03 | High |
| L6 | Training domain (synthetic day HyTES, d1 sensor model, non-PAN maps) is far from dev2 above 1 km | Medium (image statistics; the causal link is not proven) |
| L7 | Finding failures where they exist (d1: ambiguous repetitive texture) can be addressed by a matcher; the adapters help there | Medium-high |

### Plan items

Each has: expected gain / cost / risk / cheapest test / decision rule.

1. **Position-precision diagnosis on dev2.** No training, CPU replay.
   - Split the position error into height error, attitude / tilt error, homography centre error and map offset, using the logged ray, pnp, tilt and height fields.
   - Gain: it tells us where the 0.13 is. Cost: half a day of CPU. Risk: none.
   - Rule: an item whose share is ≥ 0.03 of score becomes the next target.
2. **Investigate the +7 m dev2 offset**, for understanding only.
   - Check its consistency across dev2 folds, heights and heading; compare d1. Ask the organisers whether the final map is from the same Cartosat ortho chain and whether "no GCPs" implies a similar bias.
   - Cost: hours. No adoption is possible under the per-frame rule unless you change it.
3. **A trustworthy selection set.**
   - (a) Re-score every old arm on position error at pair level, using exact stage-0 labels (centre error in sigma), not inlier points.
   - (b) Build a "dev2-like" synthetic eval: HyTES renders with dev2-matched sensor statistics (FPN 0.20, gradient target, vignette, obstruction mask) and Cartosat-like PAN maps.
     - Fidelity target: the image-statistics table above.
     - It uses dev2 *images* (statistics), never dev2 scores. Your OK is needed, because it uses the organisers' images.
   - Rule: the new metric is accepted only if it ranks the 6 existing arms in the same order as d1 (Spearman ≥ 0.6). d1 used for reporting only.
4. **Localisation-aware training objective.** Add a homography / centre-reprojection loss and a near-shift contrastive term to the adapter.
   - Gain: possibly the precision term (L1 / L3). Cost: 1-2 GPU-days. Risk: medium.
   - Cheapest test: pair-level centre error and near-shift accepts at equal points.
   - Rule: centre-error median ≤ s250's and near-shift ≤ 0.015 at ≥ 8.24 points.
5. **Height-gated matcher** (adapter where finding dominates, s250 above), replay only on existing logs.
   - The gate is fixed a priori at 1,000 m: the top of all real thermal training data, which is ≤ 330 m.
   - Rule: own-dev city1 + HyTES at or above 1 km not below -0.005, and d1 / dev2 as veto only.
   - Expected: d1 +0.01-0.02, dev2 about 0.
6. **Map-side domain:** train on Cartosat-like PAN simulated from NAIP: single PAN band, 0.28 → 0.5 m resample, orthorectification error model (5-15 m shifts plus local warp). Gain unknown; cost 1 GPU-day; cheapest test is the pair level with the new metric.
7. **Real data acquisition** (needs your OK and probably the organisers):
   - final-camera frames at 2-3 km, at night, over hills;
   - or more organiser dev data;
   - or public airborne thermal at altitude.
   - It is the only route to L4. Cost and risk are external.
8. **Night:** evaluate s250 on Thermal-UAV night and boson eval as an other-sensor night proxy (about 2 GPU-h). It measures the day / night gap without the final camera.
   - Rule: night accuracy < 0.8 x day → night augmentation or data becomes a priority.
9. **Fixed obstruction / vignette handling:** mask the constant bottom-right obstruction and flat-field the vignette per frame from camera geometry, not from dev2 scores.
   - Cheapest test: replay on own data with a synthetic obstruction.
   - Needs your OK, because the mask shape is learnt from dev2 images.

## Verification pass (23 Nov 01:30, `ft_code/audit_data/verify_offset.py`)

### Re-checked and holding

**dev2 loss split.** Points recomputed from the run rows: 4,232 of 5,000, i.e. 0.8464 ✓. The split is position 0.132, no answer 0.020 ✓.

**HyTES is day-only.** The 33,653 rows that have no solar hour were dated from their line ids: 33,212 day, 441 unparsed, 0 night ✓.

**No new HyTES data on PARAM since hif_best (21 Nov).** No top-level dataset folder appeared after 21 Nov.

**hif_best is incomplete:** 241 of 827 line folders have no frames. The render stopped at a frame-gate or because no mosaic existed.

### Corrections to the diagnosis above

1. **dev2 low-height offset.**
   - It is **+5.8 m E / +1.3 m N** (frames below 1 km, n = 309), not +6.9 m.
   - It is consistent across folds 0, 1 and 3 (+4.2 to +6.2 m E). Fold 2 has n = 6.
   - It stays roughly constant in the **world** frame from 100 m to 1 km. A camera-mounted error would grow with height, so this is a map-fixed shift, consistent with Cartosat orthorectification without GCPs.
   - Removing it (diagnostic only; not allowed per frame) gains just **+0.029**. That is the real size of its cost, so "costs most of the low-band loss" overstated it.
   - d1 shows about -1 m E / +2 m N, about +0.002.
2. **Above 1 km the bias is camera-frame and grows with height.**
   - Forward / right: +7.5 / +6.6 m at 1-1.5 km and **+10.5 / +17.3 m** at 1.5-2.1 km.
   - That is a systematic attitude (mount / boresight) error of about 0.4-0.6 deg. It is the same effect as the audit's "mount calibration, +0.07 if same airframe".
   - So the high-band position loss is partly a **systematic installation error**, not only random pose noise.
3. **The "about 70 frames flip at the 1-sigma edge" reading was not re-verified** frame by frame. Only the symmetric up/down counts are measured.

### Datasets missing from Part 1

- **`bhavesh_testing/datasets`**, public real thermal:
  - HIT-UAV: 1.7 GB, 20k files, object detection.
  - QTP UAV TIR: Tibetan plateau, 1,400 files.
  - Niwot Ridge: alpine, 25 cm TIR orthomosaics.
  - Kanderfirn: glacier, with a DSM.
  - Claryville: USGS stream testbeds.
- **`bhavesh_testing/spec_frames`** (1,501 frames, Niwot) and **`spec_frames_lowalt`** (381, Claryville + Kanderfirn):
  - Real TIR orthomosaics re-rendered as the organiser camera on a **flat plane** (no DEM), using the d1-fitted Boson sensor model.
  - Real radiometry over hilly alpine ground, but a synthetic camera, no parallax, and **no satellite map paired** yet.
- **P2** (`thermal_uav/p4data/p2`, 937 frames):
  - Real Thermal-UAV re-rendered as a contest-like camera (f 155), 100-150 m, 600 day / 337 night.
  - Day and night are confounded with village and city.
- Not inventoried in detail: `hif_strips`, `hif_spider`, `ideaforge_{gironde,salton,stripe}_frames` (renders of single HyTES lines), `coarse_split/ds` (retrieval training manifest).

### Coverage map update

Niwot Ridge, Kanderfirn and QTP are the only **real-thermal sources over hilly or alpine ground**. None of them is paired with a satellite map, and their renders have no parallax. They do not fill the "hilly, final camera" cell, but they could supply real-radiometry texture for it if maps were fetched (your OK needed).

## Plan item 1 result: position diagnosis (23 Nov)

CPU replay of the current best's logged answers (`ft_code/audit_data/posdiag.py`, output `audit_data_1123/posdiag.txt`).
- The answer is the ray position P = G + O:
  - G = image centre on the map (from the match);
  - O = camera-to-ground-centre offset (height x tan(tilt)).
- Counterfactual scores are relative to a replay base that scores only frames with a ray answer: dev2 0.8456 (logged 0.8464); d1 0.9060, because 15 d1 answers come from the coarse last-answer rule and carry no ray.

**Error model, fitted on answered frames after removing the per-band mean:** E|err|^2 = sg^2 + (theta h)^2.

| | sg (height-independent: map / homography / label) | theta (attitude, grows with height) | constant mount part of the attitude error (frames >= 350 m, heading frame) |
|---|---|---|---|
| dev2 | 4.8 m | 0.93 deg rms | 26 % (mean +0.40 deg forward, +0.32 deg right; per-frame sd 0.60 / 0.63 deg) |
| d1 | 1.3 m | 1.21 deg rms | 79 % (mean -0.51 deg forward, +1.01 deg right; per-frame sd 0.48 / 0.32 deg) |

**dev2 counterfactuals** (diagnostic upper bounds, not adoptable as such):

| Variant | Score | Change |
|---|---|---|
| Perfect attitude (height-proportional part removed) | | **+0.090** (1,000-1,500 m 0.842 → 0.958; 1,500+ m 0.751 → 0.931) |
| Per-band bias removed (cross-frame, forbidden) | | +0.039 (mostly below 350 m: 0.824 → 0.916) |
| Both | | +0.126 |
| No height-match term | | -0.054 (the height match helps) |
| PnP position instead of the ray | 0.159 | |
| Image-centre point only (no offset) | -0.52 | |

**d1 counterfactuals:** perfect attitude +0.020; bias +0.002.

**Rule (item 1: a component worth >= 0.03 becomes the next target):**
- **Per-frame attitude error on dev2 (+0.09 upper bound) is the next target.**
  - About 74 % of it is per-frame noise (0.6 deg rms per axis). Only the image itself can correct that per frame, through the image-tilt layer, whose input is the matcher's correspondences.
  - The rest is a constant mount offset, which the per-frame rule forbids calibrating.
- **The dev2 band bias (+0.039)** also passes the size bar, but removing it is cross-frame, so it goes to you as a question (organisers / rule), not to work.
- **On d1** the position terms are small (+0.02). d1's loss is finding (section 2.1).

**Consequence for the matcher work:** a better matcher helps dev2 only if its correspondences give a better image-tilt / attitude estimate. The selection metric for the next matcher should therefore be attitude (tilt) error from the matches on exactly-labelled pairs, not inlier points.

## Tilt diagnosis (23 Nov): what limits the image-tilt estimate

CPU replays only.
- Scripts: `ft_code/audit_data/tiltdiag.py`, `tiltan.py`, `tilt_logs.py`, `tilt_resid.py`, `tilt_field.py`, `tilt_aligned.py`.
- Outputs: `audit_data_1123/tiltan.txt`, `tilt_logs.txt`, `tilt_resid.txt`, `tilt_aligned.txt`, the `tilt_field` job log.
- **Inputs:** the 482 dumped dev2 answers (inliers, rectified query, IMU R, K, h, tile) and the truth-implied correction dtruth.
  - dtruth is a 0.1-deg grid search that puts each answer nearest the truth.
  - It also absorbs the height-independent position error, so it has its own noise: about 0.9 deg below 350 m, 0.3 deg at 350-1,000 m, 0.15 deg at 1,000-1,500 m, 0.1 deg above.
- **Harness check:** ideal matches made from the dtruth pose return dtruth exactly (error 0.00 deg).
- **d1 has no dumps**, so the fusion part was replayed from the run logs for both sets (`tilt_logs.py`). It agrees with the dump replay on dev2 (w 0.25: 0.8590 vs 0.8587).

### 1. Breakdown, dev2 frames >= 350 m (353 frames)

Robust SD of (estimate - dtruth), per axis, reference noise removed.

| Part swapped | Error (deg) | Reading |
|---|---|---|
| grid matches (8-px coarse) | 1.01 | |
| refined (oriented-gradient sub-pixel) | 0.73 | refinement helps |
| **shipped (refined, 40th-percentile distinctiveness)** | **0.62** | (by band: 0.59 / 0.58 / 0.87 deg at 350-1,000 / 1,000-1,500 / 1,500+ m) |
| shipped, matches subsampled to 1/2 / 1/4 | 0.68 / 0.65 | **not count-limited**: independent noise would double at 1/4 |
| shipped, central half of the frame only | 1.20 | spread matters; frames already use the whole frame (spread 0.14 of the width) |
| RANSAC PnP (2 px) | 0.63 | **no outlier problem** |
| principal point +5 px | 0.64 | moves the constant only (0.1-0.2 deg = mount-like) |
| DEM ground | n/a | dev2 relief under the points is < 20 m everywhere (planar used) |
| IDEAL matches + independent noise 1 / 2 / 4 px | 0.10 / 0.20 / 0.40 (raw SD) | the shipped 0.62 would need > 4-6 px of independent noise |

- **Spearman of the per-frame error** with 1/sqrt(n matches) +0.27, 1/spread +0.07, height 0.00.
- **PnP residual field** (182 frames): reprojection rms 1.76 px (original pixels). **30 % of the residual variance is a smooth field** (affine + quadratic + radial-cubic): an independent-noise field of that size would give about 3 %. Radial correlation -0.09 (weak).
- **What the image tilt cannot see:** the residual correlates with the matched-scale (height-error) proxy at -0.37 on axis x (heading-proxy 0.02-0.11, roll 0.00). Heading, scale and roll proxies explain 16 % (x) / 2 % (y) of the variance.

**Reading.** The independent precision of the matches is **not** the limit of the 0.6 deg:
- More or fewer matches change nothing.
- The ideal-match curve shows that sub-pixel noise of independent matches would give 0.1-0.2 deg.

The limit is a **systematic, smooth geometric mismatch inside each frame**, about 1 px, enough for about 0.5 deg of tilt at this field of view. Candidates:
- lens model;
- map orthorectification warp;
- scene-dependent feature displacement between thermal and PAN;
- plus some tilt / height coupling.

**E4 fits this picture.** A better-localised learned fine stage could not beat the hand-made refinement (0.95 vs 0.54 deg), because per-match precision is not what limits the tilt. Its learned matches were also less precise than the CFOG refinement.

**Not yet separated:** lens model vs map / scene as the source of the smooth field. Cheap test: if the field's coefficients are the same in every frame (in image coordinates), it is the lens; if they vary with place, it is the map or scene.

### 2. Fusion (weight 0.25, gate 3 deg)

**Scores on answered frames, replayed:**

| | w 0 | **w 0.25 (shipped)** | w 0.5 | w 0.75 | Weight chosen on 4 spatial folds, scored on the 5th |
|---|---|---|---|---|---|
| dev2 (490 answered) | 0.8047 | 0.8590 | **0.8784 (+0.019)** | 0.8743 | 0.55 in 4 folds, 0.65 in 1 → 0.8792 |
| d1 (463 answered) | 0.9646 | 0.9784 | **0.9844 (+0.006)** | 0.9819 | 0.45 in 4 folds, 0.7 in 1 → 0.9827 |

**Measured error model, frames >= 350 m:**
- Image tilt error: dev2 0.62 / 0.58 deg, d1 0.73 / 0.39 deg.
- IMU error (dtruth SD): dev2 0.54 / 0.65 deg, d1 0.41 / 0.39 deg.
- Mean IMU offset (mount): dev2 (-0.52, -0.43) deg, d1 (+0.50, -1.26) deg.
- The Bayesian weight for equal per-frame errors is about 0.5. The least-squares weight on the tilt is 0.4-0.65 with constants, and 0.15-0.45 for the per-frame part alone.

**Below 350 m** the image tilt is a poor sensor (error 1.3-1.9 deg against an IMU error of 0.9-1.5 deg; per-frame weight about 0). Fusion there only helps through the mount constant.

**Aligned-camera simulation** (dev2 with the mount constant removed first, cross-validated):

| | No fusion | w 0.25 | w 0.5 | w 0.75 |
|---|---|---|---|---|
| Score | 0.8747 | **0.8956 (+0.021)** | 0.8884 (+0.014) | 0.8730 |

- The old statement "on an aligned camera fusion is neutral (+0.0004)" was measured with the **grid** tilt (about 1.0 deg error). With the shipped refined tilt, fusion gains +0.021 even on an aligned camera.
- On an aligned camera the best weight stays near 0.25. Moving to 0.5 costs -0.007 there, mostly below 350 m and above 1,500 m.
- **Why 0.25 was kept, re-examined:** 0.25 was chosen on 19 Nov with the grid tilt (error about 1.0 deg). Refinement (20 Nov) cut the image error to about 0.6 deg, but the weight was never re-derived.
- **Both organiser cameras show a mount offset** of 0.5-1.3 deg (dev2 and d1, different airframes or installs), and both prefer about 0.5 by cross-validation. Each frame's image measures the mount, so a higher weight corrects it per frame without any cross-frame calibration.
- **The remaining risk:** if the final camera is perfectly aligned, w 0.5 costs about 0.007.

### 3. Where the work goes

| Limit | Confidence | Realistic gain |
|---|---|---|
| Fusion weight mis-set for the refined tilt | **High**: consistent on dev2 and d1, physical reason (error model) | dev2 +0.019, d1 +0.006 (w 0.5); aligned-camera risk -0.007 |
| Systematic in-frame geometric mismatch (~30 % smooth residual) | Medium: measured, source unresolved | Unknown; if it were removed, the ideal curve says the image tilt could approach 0.2 deg (attitude part worth up to ~+0.07 on dev2) |
| Tilt / height coupling (r -0.37 on x) | Medium | Small (16 % of x variance) |
| Independent match precision / count | **High that it is NOT the limit now** | about 0 |

**Decision:** the solver and fusion dominate, not the matches. So no matcher-selection metric and no matcher training for tilt yet.

**Proposed fixes** (each a CPU replay first, with its rule fixed now):
1. **Fusion weight from the error model**: w = s_imu^2 / (s_imu^2 + s_img^2), using per-band image errors measured on own data, applied above 350 m; w 0.25 below.
   - Replay test on dev2 and d1 logs.
   - Rule: adopt for a live check only if both sets gain >= +0.005, with 0 new wrong answers and an aligned-camera loss <= 0.01.
   - Then a live d1 + dev2 run (your OK) with the same rule plus dev2 impostor false accepts <= 3 / 500.
2. **Lens vs map test for the smooth field**: per-frame field coefficients, compared across frames and places.
   - If they are common in image coordinates (lens): a per-frame-legal fix is a per-frame k1 / principal-point term inside the PnP. Replay rule: shipped error -0.1 deg on both axes at >= 350 m, and both sets' score not down.
   - A camera re-calibration from dev2 frames would be cross-frame, so that is your decision.
   - If they vary with place (map / scene): a robust or local solve, e.g. down-weighting points by local consistency. Same rule.
3. **Joint tilt + height PnP** (use the image's own scale with the tilt). Replay rule: x-axis error down >= 0.05 deg and score not down on either set.
4. **Matcher-for-tilt metric:** deferred. It is revisited only if fixes 2-3 bring the image error below about 0.4 deg, where match precision would start to matter (ideal curve).

## Tilt work, round 2: rules written before any result (23 Nov)

**Data limit:** inlier dumps exist for dev2 only (482 frames). For d1 only the run logs exist: per-frame image tilt, refined-match count, answer, ray. So:
- Step 1 (fusion) and the d1 parts of step 4 replay from logs on both sets.
- Steps 2 and 3 (and step 4's PnP covariance) need inliers. They run on dev2 now. **d1 needs a dump run** (live; your OK), and every adoption waits for it.

**Undistortion, checked at the source:** frames are undistorted **once**, by the loader (`nadir/d1.py`):
- OpenCV with the CSV model (k1, k2, p1, p2, k3);
- pinhole K with f = mean(fx, fy) and the CSV principal point;
- engine `dist = None`.

The engine's image-tilt PnP (pinhole, no distortion) and the dump harness are therefore consistent. Engine-logged and harness tilts differ per frame (r 0.47 / 0.29; different runs give different inlier sets), but have the same error against dtruth (0.63 vs 0.64-0.67 deg).

**Step 1, fusion weight by band:** w = 0.5 at h >= 350 m, 0.25 below, gate 3 deg unchanged. Replay from logs on all 500 frames of each set. Pass if:
- dev2 and d1 each gain >= +0.005 over the shipped w = 0.25;
- 0 new wrong answers (points -20);
- aligned-camera simulation (dev2 dumps, mount constant removed, cross-validated) loss <= 0.01 vs w = 0.25.

If it passes: prepare (not launch) the live d1 + dev2 run, with the extra rule of dev2 impostor false accepts <= 3 / 500.

**Step 2, source of the smooth in-frame distortion** (dev2 dumps; PnP residuals of the shipped matches):
- **Lens:** mean residual field on an 8 x 6 grid of image coordinates.
  - "Consistent" if the split-half (spatial folds A vs B) correlation of the binned field is >= 0.5.
  - It is then characterised by fitting radial k2 / k3, tangential p1 / p2 and a focal scale to the mean field.
  - Fix replay: subtract the field fitted on the other folds (one model per camera, offline) before the PnP. **Pass: shipped tilt error down >= 0.05 deg on both axes at >= 350 m and score not down; adoption only after the same holds on d1.**
- **Map warp:** residuals mapped to ground coordinates in 150 m cells. A fixed warp is present if residual vectors of different frames in the same cell correlate (r >= 0.3, >= 30 cell pairs).
- **Relief:** Spearman between a frame's smooth-field magnitude and its GLO-30 relief under the matches. Relevant if |rho| >= 0.2.
- **Thermal-PAN displacement:** mean ground-frame residual direction against the Cartosat sun azimuth (121.6 deg; shadows toward 301.6 deg). Relevant if the circular mean resultant is >= 0.2 and within 30 deg of the shadow axis.
- **Share of the tilt error per source:** the tilt error before and after removing each source's fitted part (lens field), and the variance explained (the others).

**Step 3, joint tilt + height / scale** (dev2 dumps):
- (a) the focal scale (-2.8 %) applied to K;
- (b) the PnP's own camera height used to correct the tilt-height coupling (tilt re-solved with the height fixed to the PnP height, then compared).

Pass: x-axis error down >= 0.05 deg and dev2 score not down per band. d1 later (dumps).

**Step 4, per-frame weight:** w_i = s_imu^2 / (s_imu^2 + s_i^2).
- s_i comes from the frame's own uncertainty. dev2: PnP covariance from the Jacobian x residual variance. d1 and dev2: from logs, the refined-match count.
- It is calibrated so the band median equals the measured band image error; s_imu is the measured IMU error per band.

Pass: beats the step-1 band weight by >= +0.003 on dev2 and is not worse on d1.

**Tracking:** the shipped tilt error (>= 350 m) is reported after each step. Below 0.4 deg, the matcher-for-tilt metric comes back.

## Tilt work, round 2: results (23 Nov; CPU replay only)

Outputs: `audit_data_1123/tilt_eval.txt`, `resid_an.txt`, `dem_tilt.txt`, `joint_tilt.txt`, `pf_weight.txt`. Scripts: `ft_code/audit_data/`.

### Step 1: band fusion weight (0.5 at >= 350 m, 0.25 below), from the logs, all 500 frames

| Set | Shipped (w 0.25) | Band weight | Delta | New wrong | Better / worse |
|---|---|---|---|---|---|
| dev2 | 0.8418 | 0.8608 | **+0.0190** | 0 | 43 / 20 |
| d1 | 0.9060 | 0.9092 | **+0.0032** | 0 | 4 / 0 |

- The log replay scores only frames with a ray answer (15 d1 answers come from the coarse rule and are counted 0 here), so absolute values sit below the official ones. The deltas are what count.
- **Aligned-camera simulation** (dev2 dumps, per band, w 0.25 → 0.5 above 350 m): 350-1,000 m 0.9378 → 0.9378, 1,000-1,500 m 0.8771 → 0.8781, 1,500+ m 0.8987 → 0.8792. That is about -0.003 overall, within the 0.01 limit.
- **Rule: FAILS on the d1 clause** (+0.0032 < +0.005). dev2 and the aligned check pass.
- **Why d1 can't reach the bar:** d1 has only 44 frames at >= 350 m, the only frames the change touches. +0.005 overall would need +0.57 points per touched frame. Under the pre-registered rule the live run is therefore **not prepared**. A rule scaled to the frames each set can move is your decision.

### Step 2: source of the smooth in-frame distortion (dev2; 482 frames, 353 at >= 350 m)

| Source | Test | Result | Rule |
|---|---|---|---|
| Lens | split-half correlation of the mean residual field (image coords, 48 bins) | +0.48; field magnitude 0.12 px median, 0.42 px max | not consistent (< 0.5) |
| Lens | pooled fit dk1 / dk2 / p1 / p2 / focal | dk1 -0.033, dk2 +0.035, tangential ~0, focal +0.65 %; explains 1.3 % of the residual variance | |
| Lens | fix replay: subtract the other folds' field (CV) | tilt error 0.64 / 0.67 → 0.62 / 0.69 deg | fails (needs -0.05 on both) |
| Map warp | different frames, same 150 m cell, ground residual vectors | r +0.16 (79,496 pairs); same frame r +0.35 | below 0.3: weak |
| **Relief** | Spearman with GLO-30 relief under the matches (median 6 m, p90 12 m) | smooth-field magnitude +0.53; abs tilt error +0.35; the measured relief predicts ~0.95 px parallax at the frame edge (= the field size) | **relevant** |
| Thermal-PAN vs sun | axial direction of the ground residuals against the shadow axis | mean resultant 0.018 | not relevant |

**The source is terrain relief that the planar PnP ignores.** The engine's DEM-in-tilt is switched off by `dem_gate_m = 20`, because dev2's relief under the matches is below 20 m everywhere. But 5-10 m of relief at 1 km is already about 1 px at the frame edge.

| Tilt from the same shipped matches, GLO-30 heights in the PnP, no gate | Planar x / y | 3D x / y |
|---|---|---|
| >= 350 m | 0.64 / 0.67 | **0.54 / 0.54** |
| 350-1,000 m | 0.57 / 0.73 | **0.43 / 0.50** |
| 1,000-1,500 m | 0.70 / 0.47 | 0.70 / 0.47 |
| 1,500+ m | 0.87 / 0.87 | 0.75 / 0.80 |
| relief 0-5 m (>= 350 m) | 0.45 / 0.57 | 0.42 / 0.45 |
| **relief 5-10 m** | 0.87 / 0.68 | **0.60 / 0.54** |
| relief >= 10 m | 1.01 / 0.81 | 1.04 / 0.98 (GLO-30 too coarse or noisy there) |

**Fusion score** (dev2 dumps, answered frames):

| | w 0.25 | Band weight |
|---|---|---|
| Planar | 0.8587 | 0.8815 |
| 3D | 0.8629 | 0.8900 |

- **Physical explanation:** tilt from perspective needs the ground's true shape, and a 6-10 m bump under part of the frame looks like a tilt.
- **Legal:** per frame, using the DEM the engine already has.
- **Transfer:** likely wherever relief is >= 5 m, which includes the hilly final test, but **not tested on d1** (no dumps). d1 is urban / vegetated, where GLO-30 (a surface model) includes buildings and canopy, which is why the 20 m gate was set.

### Step 3: tilt + height / focal coupling (dev2 dumps, on the 3D tilt)

| >= 350 m | Free 6-DoF (reference) | Focal x 0.972 | Height fixed to the given height |
|---|---|---|---|
| Tilt error x / y | 0.54 / 0.54 | 0.54 / 0.56 | 1.77 / 1.98 |
| Fusion score (band weight) | 0.8900 | 0.8828 | 0.7832 |

- The PnP's own height is +2.5 % above the given height (median; p10 +1.0 %, p90 +7.1 %): the same scale offset as before.
- Forcing the given height pushes that offset into the tilt. Correcting the focal length does not help.
- **Rule: no gain.** The current free solve already handles the coupling best. Nothing to change.

### Step 4: per-frame weight (dev2 dumps, 3D tilt)

- The frame's own PnP covariance predicts its tilt error: Spearman 0.30-0.66 per band.
- s_i is calibrated per band to the measured error, s_imu = per-band RMS of dtruth (includes the mount); weights at >= 350 m: median 0.66, p10 0.30, p90 0.90.

| | Score |
|---|---|
| Band weight 0.5 / 0.25 | 0.8900 |
| Bayes weight per band (error model) | 0.8952 |
| **Per-frame weight** | **0.9017 (+0.0117 vs band weight)** |

- Rule: >= +0.003 on dev2, **passes on dev2**; d1 not testable without dumps.
- Caveat: the per-band calibration uses dtruth once per band, and s_imu includes dev2's mount offset. A dev2-only number is partly in-sample.

### Where the tilt stands, and what needs your decision

- **Tilt error (>= 350 m):** shipped 0.64 / 0.67 deg → with GLO-30 3D, no gate: **0.54 / 0.54** (350-1,000 m 0.43 / 0.50).
- Not yet below 0.4 deg, so the matcher-for-tilt metric stays deferred. The 350-1,000 m band is close.
- **dev2 replay chain** (answered frames, dumps): shipped 0.8587 → band weight 0.8815 → + 3D tilt 0.8900 → + per-frame weight 0.9017.
  - That is **+0.043 over the shipped pose layer**, entirely from per-frame physics: terrain heights, and each frame's own uncertainty.
  - dev2 is partly in-sample for the pose layer, so **every one of these needs d1**, and d1 has no inlier dumps.
- **Decision for you:**
  - (1) OK a **d1 dump run**: the shipped config with inlier dumping on, 500 frames, PARAM, about 1 node-hour. Steps 2-4 can then be replayed on d1.
  - (2) Whether the step-1 rule should scale to the frames a change can move (d1: 44 frames at >= 350 m).

## Round 3: rules written before any result (23 Nov)

**d1 dump run (approved, launched):**
- PARAM job 810617.
- Engine `audit_1121/engine_dump` = engine_g1 plus a research-only `NADIR_DUMP_DIR` pose dump in `result_oblique`. It writes the same keys as the 18 Nov pnpdiag dumps; answers are unchanged.
- Arm `gate20` (current best), d1raw 500 frames, 3 parts, tag `d1_dump_g20`, dumps in `audit_1121/d1_dump/`.
- **Answer check:** the d1_dump_g20 rows must equal d1_gate20 frame for frame (status, points). Otherwise the dumps are not of the current best and are reported as such.

**Replays on d1** (same scripts as dev2; d1 dtruth computed the same way: 0.1-deg grid search):
- step 2: lens / relief / map tests;
- 3D tilt without the 20 m gate;
- step 3;
- step 4.

Each keeps its round-2 rule.
- **Adoption candidates** (3D tilt without the gate, per-frame weight) additionally need: d1 score not down and 0 new wrong answers on d1.

**Step 5a, MAP pose with an IMU prior** (per frame, one optimisation; replay on both sets' dumps):
- Cost = sum of Huber(reprojection residual / s_px) over the shipped refined matches, with GLO-30 heights on the object points, plus:
  - tilt prior: (tilt - IMU tilt)^2 / s_t^2;
  - heading prior: (yaw - IMU yaw)^2 / s_y^2;
  - height prior: (h - h_given)^2 / s_h^2.
- Priors from the measured covariances:
  - s_px = the frame's own residual rms;
  - s_t = the per-band IMU tilt RMS measured on own data (incl. mount);
  - s_y = 2 deg;
  - s_h = 3 % of h. Step 3 found the given height +2.5 % low; a bias term is not added unless the prior alone fails.
- Focal / scale are not solved: step 3 showed no gain, and the principal point / mount degeneracy was -0.99.
- The answer uses the MAP tilt fully (no separate blend). Variants: (i) MAP tilt only; (ii) MAP tilt + MAP height in the ray offset.
- **Pass** if, against the best round-2 chain (3D tilt + per-frame weight):
  - dev2 not worse and d1 >= +0.002;
  - or both not worse with a tilt error >= 0.05 deg lower;
  - and 0 new wrong answers.

It replaces steps 3-4 if it passes.

**Step 5b, dense feature alignment** (prototype, replay, starting from 5a's pose, IMU prior kept):
- Minimise robust L2 distances between L2-normalised dense features of the query (original undistorted image) and of the map crop, sampled at the reprojection of a grid of query pixels through the DEM, over the 6-DoF pose with the 5a priors (Gauss-Newton / LM).
- Features: training-free only (oriented-gradient CFOG as used by the engine; DINOv2 ViT-S/14 or B/14 patch features from the weights already on PARAM). **DINOv3 needs a download: asked before fetching, not done.**
- No lens term (step 2 does not point at the lens).
- **Promising** if it lowers the tilt error >= 0.05 deg on both sets at >= 350 m with a score not down. Learned (PixLoc-style) features only after that, and only with your OK (training).

**Step 5c, Orin cost:** per variant, CPU time per frame here, the operation count (iterations x points), the feature extractor and its memory, against the 27 s budget (30 s limit). Anything above about 1 s on the Orin is flagged.

**Literature notes** (read 23 Nov; subagent summaries of the arXiv pages plus a web search):
- OrthoLoC / AdHoP and AeroMap3D: DSM / DEM-lifted 2D-3D PnP, no attitude prior, no thermal.
- PixLoc / Pixel-Perfect SfM: featuremetric LM.
- MCLoc: training-free particle filter on pretrained features; better at night.
- Newer: OrthoTrack (arXiv 2606.25245), DSM-lifted dense matches per frame on video.
- None evaluates thermal-to-PAN.

## Round 3: results (23 Nov)

**d1 dump run (job 810617, engine_dump, 500 frames, 0 tracebacks):** 463 pose dumps, one per answered frame with a ray answer.
- **Answer check passes:** d1_dump_g20 equals d1_gate20 on all 500 frames (status and points identical; one err_m differs by > 1 cm at the same points); accuracy 0.9292 both.

**Replay on the dumps of both sets** (`pose_replay.py` → `pose_eval.py`). Answered dumped frames, scores relative to the shipped planar w 0.25. The per-frame-weight calibration and the per-band IMU tilt RMS were fixed on dev2 before d1 was replayed: cal = {0-350: 94.7, 350-1,000: 15.4, 1,000-1,500: 5.41, 1,500+: 5.74}; s_imu = {1.70, 0.77, 0.75, 0.89} deg.

| Chain | dev2 (482) | d1 (463) | New wrong (dev2 / d1) | Better / worse (dev2 / d1) |
|---|---|---|---|---|
| shipped: planar, w 0.25 | 0.8587 | 0.9784 | | |
| planar, band weight 0.5 / 0.25 | +0.0228 | +0.0035 | 0 / 0 | 37 / 9, 4 / 0 |
| 3D tilt (GLO-30, no gate), band weight | +0.0313 | +0.0069 | 0 / 0 | 47 / 8, 9 / 1 |
| **3D tilt, per-frame weight** | **+0.0429** | **+0.0121** | 0 / 0 | **63 / 10, 14 / 0** |
| 5a MAP (tilt) | +0.0400 | +0.0052 | 0 / 0 | 86 / 36, 22 / 16 |
| 5a MAP (tilt + height) | +0.0330 | +0.0009 | 0 / 0 | 89 / 46, 23 / 22 |

**Tilt error, d1 >= 350 m** (only 44 frames):

| | x / y |
|---|---|
| planar | 0.71 / 0.39 |
| 3D | 0.72 / 0.43 |
| MAP | 0.65 / 0.33 |

- **Below 350 m on d1** (419 frames): planar 1.64 / 1.40 → 3D 1.44 / 1.30 → MAP 1.19 / 1.18. The d1 gain of the per-frame chain is mostly here (0.983 → 0.993).
- The PnP's own height sits above the given height on d1 too: +5.9 % below 350 m, +8.0 % above. (dev2: +4.9 % / +2.1 %.)

**Verdicts:**
- **3D tilt without the 20 m gate + per-frame weight:** round-2 rules pass on both sets.
  - dev2 +0.043 and per-frame >= +0.003 over the band weight.
  - d1 not down (+0.012), 0 new wrong answers on either set, 14 better / 0 worse on d1.
  - **Physical explanation:** terrain relief of a few metres distorts the perspective the tilt is read from. The frame's own PnP covariance says how far to trust its tilt.
  - **Candidate for the live check** (prepared, not launched; your OK).
- **5a MAP: FAILS its rule.** dev2 -0.003 and d1 -0.007 against the per-frame chain.
  - It is better below 1 km on dev2 (0-350 m 0.853 vs 0.837, 350-1,000 m 0.978 vs 0.958) but worse above 1 km (0.863 / 0.836 vs 0.902 / 0.878).
  - MAP with height is worse still: freeing the height pulls in the +2-8 % scale offset.
  - The joint optimisation does not beat solve-then-blend with a per-frame weight here. Its below-1-km advantage is a lead (a band-limited MAP), but it was not pre-registered, so not adopted.

**Step 2 on d1** (`resid_an_d1.txt`; 44 frames >= 350 m, so thin):
- Lens: pooled fit dk1 -0.046, dk2 +0.048, focal +0.95 %. Same signs and size as dev2 (-0.033, +0.035, +0.65 %), so it may be camera-type level. But it again explains only 1 % of the residual variance, and removing the field changes the tilt by +0.06 / -0.01 deg. **Not the lens.**
- Relief: Spearman with abs tilt error +0.37 (dev2 +0.35); the relief under the matches (median 4.6 m at 100-350 m) predicts about 2.1 px at the frame edge. **The relief explanation holds on d1.**
- Map warp: r +0.26, below 0.3.
- Sun: resultant 0.12, using dev2's sun azimuth because d1's Cartosat metadata is gone. Not relevant.

**Step 5b, dense feature alignment** (CFOG-style features, render-and-compare through GLO-30, 5a priors; 160 dev2 frames >= 350 m):

| | x / y |
|---|---|
| Starting pose (MAP) | 0.44 / 0.48 deg |
| Dense alignment | 0.54 / 0.44 deg |

- **Not promising** (rule: -0.05 deg on both axes). Not run on d1.
- Thermal-to-PAN direct alignment of gradient features does not beat the sparse refined matches here.
- DINOv2 patch features (14 px) are coarser still. DINOv3 needs a download (your OK). Learned PixLoc features need training (your OK). Neither was started.

**Step 5c, Orin cost:**

| Variant | Cost |
|---|---|
| 3D tilt without the gate | one iterative PnP on 100-400 points plus a DEM lookup per match: < 5 ms (the engine already does this when the gate opens) |
| Per-frame weight | one projectPoints Jacobian and a 6 x 6 inverse: < 1 ms |
| MAP 5a | ~3 x 200 LM evaluations on ~300 points: ~20-50 ms in numpy here |
| Dense 5b (Python prototype) | 7 s per frame on one CPU core (56 renders of 80k rays + feature maps): **too slow as is**; it would need a GPU kernel, and it did not help |

**Tilt-error tracking:** best per-frame estimate at >= 350 m is dev2 0.54 / 0.54 deg (3D) and 0.46 / 0.46 (MAP, fused); d1 0.65-0.72 / 0.33-0.43. **Not below 0.4 deg:** the matcher-for-tilt metric stays deferred.

**Prepared for a live run (not launched):**
- engine copy with two config switches:
  - `image_tilt_dem_nogate` (the tilt PnP uses GLO-30 heights whatever the relief; the 20 m gate stays for the height);
  - `image_tilt_weight_frame` (w_i = s_imu^2 / (s_imu^2 + cal x PnP tilt variance), constants above);
- arm = gate20 + both switches;
- d1 + dev2 500 frames each plus a dev2 impostor run (6 parts).

Rule as round 2:
- d1 and dev2 each >= +0.005;
- 0 new wrong answers;
- dev2 impostor false accepts <= 3 / 500;
- no dev2 band >= 1 km whose cluster CI lies entirely below 0.
- **Prepared on PARAM (not launched):**
  - `audit_1121/engine_tiltpf` = engine_g1 + `ops/tiltpf_patch.py` (both switches default off; syntax checked);
  - arms `arms_d1/g20_tiltpf.json` and `arms_dev2/g20_tiltpf.json` = gate20 + `image_tilt_dem_nogate` + `image_tilt_weight_frame` (constants above).
  - Difference from the replay: the engine's 3D PnP starts from the IMU pose (the replay started from the planar solve), so live numbers can differ slightly.

## Live check result (23 Nov, 03:15): 3D tilt without the gate + per-frame weight — ADOPTED

PARAM jobs 810624 (d1 + dev2) and 810625 (dev2 impostor).
- Engine: `engine_tiltpf`. Arms: `g20_tiltpf` = gate20 + `image_tilt_dem_nogate` + `image_tilt_weight_frame`.
- 0 tracebacks in every part.
- Frames >= 26 s: d1 2 (base 1), dev2 4 (base 4).

| | Base (gate20) | g20_tiltpf | Delta, 95 % cluster CI | Better / worse | Wrong |
|---|---|---|---|---|---|
| d1 (500) | 0.9292 | **0.9404** | **+0.0112 [+0.0035, +0.0173]** (6 cells) | 14 / 0 | 1 / 1, new 0 |
| dev2 (500) | 0.8464 | **0.8832** | **+0.0368 [+0.0219, +0.0574]** (32 cells) | 61 / 15 | 0 / 0, new 0 |
| dev2 above 1 km (191) | | | +0.0398 [+0.0055, +0.0780] | | |
| dev2 impostor (500) | 3 false accepts + 21 leaks | **3 false accepts (0.60 %) + 21 leaks** | | | |

- dev2 bands (description only): +0.009 / +0.053 / +0.027 / +0.055.
- d1 bands: +0.010 / +0.027.

**Rule** (each set >= +0.005; 0 new wrong answers; dev2 false accepts <= 3 / 500; no dev2 band >= 1 km with its CI entirely below 0): **all pass → adopted.**
- Caveat kept: the weight constants came from dev2 dumps; d1 confirms transfer (+0.011, 14 / 0).

## Validation of the adopted g20_tiltpf, rules written before results (23 Nov)

The new config is **provisional** until all three checks pass.

### 1. Stress suite (PARAM, paired)

- **Comparison:** the new arm (gate20 + `image_tilt_dem_nogate` + `image_tilt_weight_frame`) against the previous current best (gate20), on the same frames.
- **Engine and frames:** both arms run on the same engine (`engine_tiltpf`; the switches off = engine_g1 behaviour), on the audit's stress sets (dev2 frames, `terrain120.txt` 120 frames unless noted).

| Set | Definition (as the audit's stress v2, 20 Nov) |
|---|---|
| hills (fair) | `metadata_relief80.csv`; height DEM = synthetic `dem_relief`; tilt surface = real GLO-30 (`image_tilt_dem_dir`), since the images show flat ground |
| hills + missing take-off column | `metadata_relief80_noelev.csv`, fair |
| hills + take-off off by ±60 m | `metadata_relief80_elev60.csv`, fair |
| **DEM mismatch** | `metadata_relief80.csv`, with the synthetic relief DEM used for the tilt PnP too (a DEM that disagrees with the flat-ground images) |
| Ghats parallax warp | real dev2 frames warped by real Western Ghats relief: the laptop's `sets_parallax` uploaded, `terrain120.txt` |
| 3 km | the laptop's `sets_s3k` (87 frames), original map |
| yaw ±5 deg / ±10 deg | `--err 5 0` / `--err 10 0` |
| hills + yaw 5 deg | relief80 fair + `--err 5 0` |
| night proxy | polarity-inverted queries (`NADIR_INVERT_QUERY=1`) |

**Rule (each set):**
- new >= previous - 0.01;
- 0 new wrong answers;
- 0 tracebacks;
- no frame >= 30 s.

**If a set fails:** find out why, and propose a physics-based fix (e.g. a gate on terrain-model confidence or on the solve's own uncertainty). The fix is tested on the stress set, not on dev2.

### 2. In-sample share of the dev2 gain (replay, dev2 dumps)

The per-frame weight constants (cal per band; s_imu per band) are fitted on 4 spatial folds and the held-out 5th is scored, for all 5 folds.

Reported: the cross-validated gain vs the in-sample replay gain (+0.0429 on dumps; +0.037 live), per band, especially >= 1 km. No pass threshold; this sizes the optimism.

### 3. Aligned-camera bound (replay, dev2 and d1 dumps)

The mount constant (mean dtruth, fitted on the other folds) is applied first, as if the camera were aligned. Then the new chain (3D tilt, per-frame weight) is replayed against the previous chain (planar tilt with the 20 m gate, which is planar on these flat sets, w 0.25).

**Rule:** new >= previous - 0.01 on each set.

## Validation results (23 Nov)

### Check 1, stress suite: NOT RUN (blocked by the quota stop rule)
- The stress sets, arms and queues are ready on PARAM:
  - sets `dev2/sets_parallax`, `dev2/sets_s3k`;
  - arms `st_*`;
  - queues `stage5/pair{A,B}{53,54}.txt` (18 runs);
  - `dev2_run.sh` now takes `SETDIR` and passes every extra argument (`${@:3}`, so `--err 5 0` reaches run_local); backup `.bak_1123`.
- The two jobs were submitted (810689 / 810690) and **cancelled within a minute**, because the account was at **1.978 TB** (stop rule 1.95 TB).
  - The usage comes from other jobs on the shared account (ideaforge_bvt_*, LPL_*).
  - This audit's own files: `audit_1121/d1_dump` 532 MB, `audit_data_1123` 61 MB, `audit_1121/runs` 356 MB. Deleting any of them needs your OK.
- **The new config stays provisional** until check 1 passes.

### Check 2, how much of the dev2 gain is in-sample (`validate_23.txt`)

| | Shipped | In-sample constants | 5-fold CV constants |
|---|---|---|---|
| All (482 dumped frames) | 0.8587 | +0.0429 | **+0.0413 (96 % kept)** |
| 0-350 m | 0.8124 | +0.0248 | +0.0341 |
| 350-1,000 m | 0.9067 | +0.0511 | +0.0511 |
| 1,000-1,500 m | 0.8719 | +0.0302 | +0.0302 |
| 1,500+ m | 0.8078 | +0.0701 | **+0.0441 (63 %)** |
| >= 1 km (173) | | +0.0480 | **+0.0364 (76 %)** |

The constants are stable across folds except at 0-350 m (cal 23-103) and the top band (cal 4.4-7.3).

### Check 3, aligned-camera bound (mount constant removed, CV)

| Set | No fusion | Previous (planar, w 0.25) | New (3D, per-frame weight) | New - previous | Rule (>= -0.01) |
|---|---|---|---|---|---|
| dev2 (482) | 0.8747 | 0.8956 | 0.9172 | **+0.0216** (bands +0.003 / +0.036 / +0.046 / **-0.010**) | pass |
| d1 (463) | 0.9957 | 0.9965 | 0.9965 | **0.0000** | pass |

0 new wrong answers on either set.

### Expected gain on the final test (honest estimate, before the stress suite)

**Low altitude (< 1 km, supported by d1 and dev2):**
- Live d1 +0.011 (CI +0.0035 to +0.017).
- On an aligned camera d1 gains 0.000, so d1's gain is the image correcting its large mount offset (about 1.3 deg).
- dev2 < 1 km on an aligned camera: +0.003 / +0.036.
- **Expect about 0 to +0.01** if the final airframe is aligned, up to about +0.01-0.02 if it has a d1 / dev2-like mount offset.

**Above 1 km (dev2 only):**
- Live +0.040; CV keeps about 76 % (+0.036); the aligned camera gives +0.046 at 1-1.5 km but -0.010 above 1.5 km.
- **Expect about +0.02 to +0.03.** This is unverified on hilly ground, where the gate removal matters; check 1 must run before it can be relied on.

## Stress suite, first results and a fix (23 Nov 17:00; rules for the fix written before its results)

**Finished sets** (new g20_tiltpf vs previous best gate20, 120 frames each):

| Set | Previous | New | Delta | Better / worse | New wrong | Verdict |
|---|---|---|---|---|---|---|
| hills (fair) | 0.8208 | 0.8558 | +0.0350 | 14 / 3 | 0 | pass |
| hills + missing column | 0.7050 | 0.7450 | +0.0400 | 15 / 3 | 0 | pass |
| hills + column ±60 m | 0.7500 | 0.7825 | +0.0325 | 13 / 3 | 0 | pass |
| **DEM mismatch** | 0.7858 | 0.7225 | **-0.0633** | 1 / 20 | 0 | **FAIL** |
| hills + yaw 5 deg | 0.7717 | 0.8375 | +0.0658 | 20 / 1 | 0 | pass |
| Ghats parallax | 0.7892 | 0.8000 | +0.0108 | 6 / 3 | 0 | pass |

All sets: 0 tracebacks, max 27.0 s.

**Why the mismatch case fails** (rows' own logs):
- With a DEM that disagrees with the (flat) images, the 3D tilt solve bends the pose to fit the wrong heights. The image tilt reaches a median of 3.2 deg (p90 4.9).
- The per-frame weight stays high (median 0.65): the PnP covariance measures only how well the pose is pinned down **given** the model, not whether the model is right.
- The previous best used the DEM only where its relief exceeded 20 m, and with a fixed w 0.25. It lost less.

**Physics-based fix: `image_tilt_dem_select`.**
- The 3D (DEM) tilt is used only when the terrain heights explain the image at least as well as a plane: reprojection rms(3D) <= rms(planar). Otherwise the planar tilt is used.
- The per-frame weight then comes from the chosen solve's own covariance.
- Reasoning: real relief shows as parallax that the 3D model removes; a wrong DEM adds residual.

**Replay, no-harm check on the real sets** (dumps; not a tuning step):

| Set | Adopted | Fix | 3D chosen |
|---|---|---|---|
| dev2 | +0.0429 | +0.0446 | 66 % of frames |
| d1 | +0.0121 | +0.0095 | 63 % of frames |

**Rule for the fix** (live stress runs, same frames, against the previous best gate20):
- **DEM mismatch >= base - 0.01;**
- hills (fair), hills + missing, hills + ±60 m, hills + yaw 5, parallax each >= base - 0.01;
- 0 new wrong answers, 0 tracebacks, max s < 30.

If it passes, the fix replaces `image_tilt_dem_nogate` alone in the candidate. A live d1 + dev2 confirmation (your OK) is then needed before it replaces the adopted config.

## Stress suite complete, and the fix result (23 Nov 17:30)

**Original suite** (g20_tiltpf vs gate20; `audit_data_1123/stress_score.txt`), the four sets not shown earlier:

| Set | Previous | New | Delta | Better / worse | Verdict |
|---|---|---|---|---|---|
| 3 km (87) | 0.6954 | 0.6862 | -0.0092 | 1 / 3 | pass (narrowly) |
| yaw 5 deg | 0.7633 | 0.8242 | +0.0608 | 20 / 1 | pass |
| yaw 10 deg | 0.7350 | 0.7383 | +0.0033 | 1 / 0 | pass |
| night proxy (inverted) | 0.7917 | 0.8275 | +0.0358 | 14 / 3 | pass |

- **9 of 10 sets pass; DEM mismatch fails (-0.0633).**
- 0 new wrong answers, 0 tracebacks, max 27.0 s everywhere.

**Fix `image_tilt_dem_select`** (engine `engine_tiltpf2` = engine_tiltpf + `ops/demselect_patch.py`; job 810829; `stress_score_sel.txt`), vs gate20:

| Set | Previous | Fix | Delta | Better / worse | Verdict |
|---|---|---|---|---|---|
| hills (fair) | 0.8208 | 0.8492 | +0.0283 | 14 / 5 | pass |
| hills + missing column | 0.7050 | 0.7475 | +0.0425 | 15 / 2 | pass |
| hills + column ±60 m | 0.7500 | 0.7850 | +0.0350 | 13 / 2 | pass |
| **DEM mismatch** | 0.7858 | 0.7842 | **-0.0017** | 17 / 17 | **pass** (was -0.0633) |
| hills + yaw 5 deg | 0.7717 | 0.8275 | +0.0558 | 18 / 2 | pass |
| Ghats parallax | 0.7892 | 0.8000 | +0.0108 | 7 / 4 | pass |

**All six pass:** 0 new wrong answers, 0 tracebacks, max 26.9 s. The fix removes the mismatch failure and keeps most of the hills gains. On fair hills it gives up a little against the unguarded version (+0.028 vs +0.035).

**Status:**
- **g20_tiltpf (adopted earlier) stays PROVISIONAL**: it fails the DEM-mismatch stress set.
- **g20_tiltsel** = g20_tiltpf + `image_tilt_dem_select` is the replacement candidate:
  - passes every stress set it was run on;
  - replay on the real dumps: dev2 +0.0446, d1 +0.0095.
- **Still to run before it can replace the config** (your OK):
  - live d1 + dev2 500 + dev2 impostor, same rule as before;
  - the 3 km, yaw 5 / 10 and night-proxy sets with the fix. The fix only acts where a DEM is used in the tilt, so no change is expected on those flat sets, but it is unmeasured.

## Live check of g20_tiltsel: rule written before the runs (23 Nov)

- Engine `engine_tiltpf2`; arm `g20_tiltsel` (d1 and dev2) = gate20 + `image_tilt_dem_nogate` + `image_tilt_weight_frame` + `image_tilt_dem_select`.
- Runs: d1 500, dev2 500, dev2 impostor 500 (6 parts, alone on its node), and the flat stress sets with the fix (3 km, yaw 5 / 10, night proxy).

**Rule, vs the previous best gate20** (the same as for g20_tiltpf):
- d1 and dev2 each >= +0.005;
- 0 new wrong answers;
- dev2 impostor false accepts <= 3 / 500;
- no dev2 band >= 1 km with its cluster CI entirely below 0;
- the flat stress sets >= previous - 0.01 with 0 new wrong answers, 0 tracebacks, max s < 30.

If all pass, g20_tiltsel replaces g20_tiltpf as the current best. If not, the previous best gate20 is restored as current best until fixed.

## Live check of g20_tiltsel: result (23 Nov 18:25) — ADOPTED, replaces g20_tiltpf

Jobs 810847 (d1, dev2, flat stress) and 810848 (dev2 impostor). 0 tracebacks in every part.

| | vs gate20 | 95 % cluster CI | Better / worse | New wrong |
|---|---|---|---|---|
| d1 (500) | **+0.0096 → 0.9388** | [+0.0009, +0.0164] | 12 / 0 | 0 |
| dev2 (500) | **+0.0334 → 0.8798** | [+0.0183, +0.0541] | 57 / 15 | 0 |
| dev2 above 1 km (191) | +0.0393 | [+0.0066, +0.0784] | | |
| dev2 impostor | **3 false accepts / 500 + 21 leaks** (same as gate20) | | | |

- dev2 bands: +0.003 / +0.049 / +0.030 / +0.051.
- Frames >= 26 s: d1 1 (base 1), dev2 4 (base 4).
- **Flat stress sets with the fix** (vs gate20): 3 km -0.0092, yaw 5 deg +0.0642, yaw 10 deg +0.0033, night proxy +0.0325. All pass, 0 new wrong answers, max 26.9 s.
- With the six relief sets reported earlier, **every stress set passes.**
- **Rule: all clauses pass → g20_tiltsel is the current best.**
- **Cost of the safety:** -0.0016 (d1) and -0.0034 (dev2) against the unguarded g20_tiltpf, which failed the DEM-mismatch case at -0.063.

**Expected gain on the final test** (revised for the fix):
- **Low altitude:** about 0 to +0.01, with the camera-mount caveat (on d1, the aligned-camera simulation gave 0.000).
- **Above 1 km:** about +0.02 to +0.03. dev2 only; the in-sample share at 1 km and above is about 25 %.
- **Hilly terrain:** +0.03 to +0.06 on the synthetic hills sets; robust to a disagreeing DEM.

## Where the current best (g20_tiltsel) still loses: rules written before any result (24 Nov)

Measurement only: nothing is trained, nothing is fetched.

### Step 1, loss breakdown (replay of the live g20_tiltsel rows, d1 and dev2, per band)

Every frame goes into exactly one class:

| Class | Definition | Counted as |
|---|---|---|
| ok | 10 points | |
| position | answered, 1-8 sigma | pose / map |
| coarse-rule answer | d1 answers from the coarse last-answer rule, no ray | separate class |
| wrong | -20 | matcher |
| unanswered, coarse miss | truth not within max(2 sigma, 160 m) of any coarse top-30 candidate | matcher (retrieval) |
| unanswered, fine / accept miss | truth among the coarse top 30, but nothing accepted | matcher (fine / bars) |

- **Position loss** is split, as in the position diagnosis, using the answers' own logged ray, tilt and heights:
  - height-independent part (sg);
  - attitude part (theta x h);
  - band bias.
- **Image-tilt error per band:** the tilt the engine actually applied (w x I, with I from the 3D or planar solve as logged) against dtruth from the logs (0.1-deg grid, as `tilt_cache.py`).
- **Matcher-winnable share** = coarse miss + fine / accept miss + wrong + the match-noise share of the tilt error (ideal-match curve: about 0.1 deg of the ~0.5 deg). The rest is pose / map.

### Step 3, height-gated adapter (replay of existing live rows; gate20 pose layer)

- Per frame: the adapter's row below the cut-off, gate20's row above.
- Adapter runs available on both sets: `g20_cstk`, `g20_cstk_b100`, `g20_soup`, `g20_soup_b124`, `g20_swres1`.
- **Cut-off fixed a priori at 350 m:** the top of all real-thermal training data (Thermal-UAV <= 330 m, boson <= 290 m). Not taken from dev2's bands. 1,000 m is reported as sensitivity only.
- **Rule for a live check** (under g20_tiltsel, your OK), per adapter:
  - d1 >= +0.005 against gate20;
  - dev2 cluster CI not entirely below 0;
  - 0 new wrong answers on both sets.
- dev2 is a veto only, and d1 is evaluation-only too: neither selects among adapters. If more than one adapter passes, the one with the higher own-dev screen result (STAGE1_REPORT, 21 Nov) goes forward.
- **Caveat:** these rows use the gate20 pose layer. Under tiltsel the adapter's matches also drive the image tilt, so a live tiltsel run decides.

### Step 2, HyTES regime test

**Sets:**
- Pipeline eval sets of sites never used for any training: stage-0 test (HillerMountains, WinelandsBox2ZA, TankwaKarooLVISBoxZA h2250 / h2750, DeHoopBox6ZA h2750) and stage-0 dev (SwartbergBox7ZA, CanyonLands, AgulhasBox5ZA, MeteorCrater).
- Truth from the `_s0` / `_tc` copies (stage-0 CFOG shift). Where none exists (HillerMountains), apply the stage-0 line shift from `segments_v2.csv`. Sets without a measured shift are excluded.
- Each set is tagged by map source (NAIP / Sentinel-2): a Sentinel-2 10 m map at 2-3 km is a map limit, not necessarily a matcher one.

**Checks before any run:**
- (a) **Parallax.** The render config uses `terrain_from_mosaic` (ray cast onto the HyTES height layer). On hif_best `gt/*.npz` files, the residual of a pixel → (E, N) homography fit must grow with relief / height. A set counts as **hilly** if the median footprint relief / height >= 0.05 (fixed now), from the line's mosaic height layer.
- (b) **DEM.** The engine's `dem_dir` points at dev2 tiles, so on HyTES sites the terrain switches would silently do nothing. A per-site DEM is exported from the line's mosaic height layer, resampled to 30 m (GLO-30-like), EPSG:4326 GeoTIFF. **This is an oracle surface (the renderer's own), so results are best-case for the DEM.** A real GLO-30 needs a fetch (your OK).
- (c) **Metadata.** `alt` / `alt_takeoff_pt_dem` are rewritten consistently: take-off elevation = DEM ground under the set's first frame; alt = camera height above it. A 5-frame smoke run must show the DEM applied and scale_raw within 0.2 of 1 before any full run.
- (d) **Degradation.** Frames are made dev2-like:
  - divide by the HyTES set's own mean flat field;
  - multiply by dev2's mean flat field (vignette, fixed column pattern, corner obstruction);
  - Gaussian blur fitted per height band to dev2's Laplacian / SD (as `fit_sensor_aug.py`);
  - no added noise (dev2 measured less noise than HyTES).

  **Fidelity rule:** the degraded frames' median gradient, column FPN and vignette per band within ±25 % of dev2's (`img_stats.py`), reported either way. dev2 images only, no dev2 scores.

**Input-noise levels** (hashed per filename, identical for both arms):

| Level | Per-frame attitude | Per-set mount | Yaw | Height |
|---|---|---|---|---|
| 0 | true attitude | | | |
| A (dev2-measured) | 0.6 deg rms per axis | 0.5 deg | ±2 deg | ±3 % |
| B (harsh) | 1.2 deg | 1.3 deg | ±5 deg | ±10 % |

- Level 0 isolates the matcher / homography loss. 0 → A is the pose loss.
- tiltsel and gate20 are compared at A and B **descriptively only**: the IMU is simulated, so this does not re-validate the fusion.

**Per regime** (2-3 km, 1-2 km, < 1 km; flat / hilly):
- the score;
- the step-1 classes;
- a sheet of failing frames, inspected by eye.

### Step 4, decision rule (fixed now)

**Matcher / adapter training goes next only if** some regime, on degraded frames at noise level 0, both:
- loses >= 0.10 points per frame to matcher-winnable classes (coarse miss + fine / accept miss + wrong);
- loses more there than to position.

Then: target = that regime and failure. Selection metric = pipeline score on held-out degraded HyTES sites + city1 (d1 / dev2 veto), **with its site-cluster bootstrap width measured first.** If it cannot resolve +0.01, that is said, and the metric is not used to choose.

Otherwise the next work is on the pose / map side.

**Disk and compute:** the account is at about 2.005 TB, above the 1.95 TB stop rule. The step-2 writes and runs are not started without your OK.

## Results, steps 1 and 3, and the step-2 checks (24 Nov)

### Step 1: loss breakdown of g20_tiltsel (live rows)

Outputs: `audit_data_1123/s1_loss_tiltsel.txt`, `s1_posdiag_tiltsel.txt`, `s1_tilterr_tiltsel.txt`.

| Set / band | Score | Position (1-8 sigma) | Unanswered: fine / accept miss | Unanswered: coarse miss | Wrong |
|---|---|---|---|---|---|
| dev2 < 350 m (129) | 0.827 | 0.173 | 0 | 0 | 0 |
| dev2 350-1,000 (180) | 0.960 | 0.040 | 0 | 0 | 0 |
| dev2 1,000-1,500 (104) | 0.872 | 0.089 | 0.029 (3) | 0.010 (1) | 0 |
| dev2 1,500+ (87) | 0.801 | 0.130 | 0.023 (2) | 0.046 (4) | 0 |
| **dev2 all** | **0.8798** | **0.100 (83 % of the loss)** | 0.010 | 0.010 | 0 |
| d1 < 350 m (456) | 0.938 | 0.007 | 0.035 (16) | 0.013 (6) | 0.007 (1, coarse rule) |
| d1 350-1,000 (44) | 0.946 | 0.055 | 0 | 0 | 0 |
| **d1 all** | **0.9388** | **0.011** | **0.032** | **0.012** | **0.006** |

**Position loss split** (answered ray frames; error model E|err - band bias|^2 = sg^2 + (theta h)^2):

| | sg | theta | Constant (mount) part of the attitude error | Perfect attitude, upper bound | Band bias removed (cross-frame, forbidden) |
|---|---|---|---|---|---|
| dev2 | 3.9 m (was 4.8) | 0.85 deg (was 0.93) | 7 % (was 26 %) | +0.064 | +0.030, almost all below 350 m (bias +6.7 m east there) |
| d1 | 1.7 m | 1.07 deg | 71 % | +0.010 | -0.003 |

**Image-tilt error, frames >= 350 m** (dtruth from the logs, robust SD x / y):

| | dev2 | d1 |
|---|---|---|
| IMU alone | 0.56 / 0.68 deg | 0.41 / 0.39 deg |
| raw image tilt | 0.57 / 0.53 | 0.84 / 0.40 |
| **applied correction residual** | **0.53 / 0.46** | **0.37 / 0.31** |
| median per-frame weight | 0.68 | 0.41 |
| frames where the DEM-vs-plane check rejected the 3D solve | 42 % | 31 % |

Below 350 m the image tilt is worse than the IMU on both sets (dev2 1.45 / 1.77 deg vs 1.38 / 1.51), and the weights stay low there (d1 median 0.10).

**Matcher-winnable share of the remaining loss:**
- **dev2:** finding (0.020) + wrong (0) + the match-noise part of the tilt error. The ideal-match curve puts independent match noise at about 0.1 deg against about 0.5 deg remaining; its score share is not separable here but small. **About 0.02 of 0.120 (17 %). The rest, about 0.10, is pose / map:**
  - per-frame attitude, up to +0.064;
  - the < 350 m eastward bias, +0.030, not removable per frame;
  - sg 3.9 m.
- **d1:** finding (0.044, of which 0.032 has the truth in the coarse top 30) + wrong (0.006) = **0.050 of 0.061 (82 %)**; pose 0.011.
- **Reading:** the low-altitude, cluttered d1 regime is limited by the matcher (ambiguous repetitive texture, as the earlier sheets showed). The final-camera dev2 regime, especially above 1 km, is limited by the pose. dev2's 10 unanswered frames are featureless desert, cloud or cloud shadow, about half unmatchable.

### Step 3: height-gated adapter, replay (`s3_hgate.txt`)

Adapter below the cut-off, gate20 pose layer, vs gate20:

| Adapter | Cut-off | d1 delta [cluster CI] | d1 new wrong | dev2 delta [CI] | Rule |
|---|---|---|---|---|---|
| cstk | 350 m | +0.0088 [+0.0009, +0.0167] | 0 | +0.0004 [-0.0007, +0.0029] | pass |
| cstk_b100 | 350 m | +0.0166 [+0.0000, +0.0384] | 0 | +0.0004 | pass |
| soup | 350 m | +0.0180 [-0.0008, +0.0381] | **2** | +0.0020 | **fail** |
| soup_b124 | 350 m | +0.0180 [+0.0034, +0.0299] | 0 | -0.0002 [-0.0018, +0.0029] | pass |
| swres1 | 350 m | +0.0192 [+0.0041, +0.0290] | 0 | +0.0012 | pass |

- Sensitivity at 1,000 m: d1 +0.010 to +0.022, dev2 -0.0004 to +0.0028; same wrong-answer pattern.
- Four adapters pass the 350 m rule. **By the pre-registered choice, cstk goes forward**: its own-dev screen was the highest, fold-tuned +0.0200 (21 Nov). Its bars are x1.24, close to the screen optimum of 1.30.
- dev2 has only 129 frames below 350 m and barely changes. **The gain is d1's finding failures, exactly the matcher-limited regime found in step 1.**
- These rows use the gate20 pose layer. A live tiltsel run decides, and needs your OK.

### Step 2 checks (read-only; `s2_checks.txt`)

- **(a) Parallax is real.** The renderer ray-casts onto the HyTES height layer (`terrain_from_mosaic`). On 120 hif_best gt files, the residual of a planar homography from undistorted pixels to (E, N) grows with relief: Spearman +0.84; p95 residual 0.7 px when flat, 4.3 px at relief / height 0.03-0.10, 10.5 px above 0.10.
- **(b) Relief of candidate held-out sets** (line mosaic height layer; hilly if relief / h >= 0.05):

| Set | Stage-0 split | Median height | Relief / h | Class | Truth |
|---|---|---|---|---|---|
| Swartberg | dev | 2.69 km | 0.14 | hilly | `_tc` |
| Winelands | test | 2.57 km | 0.06 | hilly | `_tc` |
| HillerMountains | test | 1.66 km | 0.19 | hilly | needs the stage-0 line shift |
| TheewatersHytesCal | test | 1.04 km | 0.07 | hilly | `_s0` |

  - **TankwaKaroo h2250 / h2750 and DeHoop h2750** (test, Sentinel-2 maps) have mosaics under `ideaforge_data_update_post_midterm/strips`; their relief is still to measure. These are the flat high-altitude candidates.
  - **NSanJacinto** (`mt_test_old_20140706174057`) is stage-0 **train**: excluded.
  - **CanyonLands, Agulhas, MeteorCrater** sets are the older `halves` renders: excluded.
- **Gaps:** no held-out flat 1-2 km set and no held-out hilly < 1 km set confirmed yet.

## Height-gated cstk under g20_tiltsel, live: rule before results (24 Nov)

- **Arm `g20_tiltsel_cstk`** = g20_tiltsel with cstk's matcher and bars: s1500 checkpoint on frozen stock, `NADIR_SWAP_BASE`; bars 179 / 233 / 233 / 399, as `g20_cstk`.
- **Run** on frames with metadata alt < 350 m only:
  - d1: 456 frames;
  - dev2: 129;
  - dev2 impostor: the < 350 m frames of both halves.
- **Combined result:** the gated rows for frames < 350 m, the g20_tiltsel rows for >= 350 m. Frames are independent and the gate uses only the frame's own metadata, so this equals a per-frame gate.
- **Caveat:** the per-frame tilt-weight constants were calibrated on s250 matches and are kept unchanged.
- **Rule, against g20_tiltsel:**
  - d1 >= +0.005;
  - dev2 cluster CI not entirely below 0;
  - 0 new wrong answers on both sets;
  - dev2 impostor false accepts <= 3 / 500;
  - 0 tracebacks; frames >= 26 s not above the base's count + 2.
- **Deployment cost if adopted:** both matchers loaded (+ one LoFTR + adapter in memory on the Orin).

## Step 2: exact sets and build, fixed before any run (24 Nov)

**Your answers:**
- step 2 goes ahead despite the quota;
- DEM = the renderer's own height layer only (no GLO-30 fetch), labelled best case, plus a mismatched copy;
- the live height-gated cstk check runs too (job 810861).

**Sets** (`s2_discover.txt`): held-out stage-0 dev / test sites, corrected truth (`_s0` / `_tc`; HillerMountains via the stage-0 line shift), a line mosaic for the DEM, no `halves` renders. 60 frames each, evenly spaced. Hilly = relief / height >= 0.05.

| Regime | Sets |
|---|---|
| 2-3 km hilly | Swartberg_tc, Winelands_tc, Tankwa 89aa_h2750, DeHoop 135315 |
| 2-3 km flat | Tankwa 7a50_h2250, DeHoop 25fe_h2750, TheewatersBox23, Langebaan |
| 1-2 km hilly | HillerMountains (NAIP 2 m), TheewatersHytesCal 134650, 135824 |
| 1-2 km flat | Tankwa 131047, LosAngelesCA (NAIP 1 m), Treviso, Ferrara |
| < 1 km flat | Suffolk, NBakersfield (NAIP 3 m), Imperial (NAIP 1 m) |

- **No held-out hilly set below 1 km exists:** a gap, reported as such.
- All ZA / IT / GB sets have Sentinel-2 10 m maps. Each result is tagged by map.

**Build** (`ft_code/audit_data/regime_build.py`):
- **DEM:** mosaic height layer, 30 m block mean → EPSG:4326, set extent + 6 km. The mismatched copy adds a smooth ±15 m field (1.5 km correlation length).
- **Take-off:** the DEM ground under the set's first frame. alt = camera height (renderer truth: 128k manifest take-off + alt, else set take-off + alt, else DEM ground + set alt) minus take-off. Scoring uses this alt.
- **Noise levels, hashed per filename:**
  - L0: true attitude;
  - LA: tilt 0.6 deg / axis, mount 0.5 deg, yaw 2 deg, height 3 %;
  - LB: 1.2 deg, 1.3 deg, 5 deg, 10 %.
- **Degradation, on the stretched frame:**
  - Gaussian blur, sigma fitted per band (< 1 km, 1-2 km, 2-3 km) to dev2's Laplacian / SD;
  - minus the HyTES mean pattern (smoothed);
  - plus dev2's mean pattern (vignette, column pattern, obstruction).
  - Fidelity reported against the ±25 % rule.

**Runs** (engine_tiltpf2; `--prior-sc`; budget 27):
- arms built from the d1 arms with `dem_dir` → the set's DEM and `mag_declination` off (HyTES yaw is true heading);
- g20_tiltsel at L0 / LA / LB, gate20 at LA / LB, all on degraded frames;
- g20_tiltsel LA on clean frames for the 2-3 km sets (the cost of degradation);
- g20_tiltsel and gate20 LA with the mismatched DEM on the hilly sets.

## Height-gated cstk under g20_tiltsel, live result (24 Nov): FAILS (d1 just under the bar)

Job 810861; scored by `ft_code/audit_data/hg_live.py` → `audit_data_1123/s3_hg_live.txt`.

| | vs g20_tiltsel | 95 % cluster CI | Better / worse | New wrong |
|---|---|---|---|---|
| d1 (456 gated frames) | **+0.0048** | [+0.0020, +0.0068] | 7 / 4 | 0 |
| dev2 (129 gated frames) | +0.0060 (below 350 m: +0.023) | [+0.0000, +0.0107] | 10 / 2 | 0 |
| dev2 impostor | 3 false accepts / 500 (unchanged) | | | |

- 0 tracebacks. Frames >= 26 s: d1 2 (base 1), dev2 0 (base 4).
- **Rule:**
  - d1 >= +0.005: **fails** by 0.0002;
  - dev2 CI not entirely below 0: pass;
  - 0 new wrong answers: pass;
  - impostor <= 3: pass.
- **Not adopted.**
- **Reading:**
  - The gain is real but small. Under tiltsel it is about half the gate20 replay (+0.0088): the tilt layer already recovered part of what cstk added.
  - The weight constants were calibrated on s250 matches and were not refitted, by rule.

## Step 2 run note (24 Nov): map preprocessing gaps (a finding in itself)

- **First launch (jobs 810866 / 810867): 74 run crashes.** Each was a frame needing a map level or scale that its map's preprocessing never built:
  - HillerMountains token level L10 (35 crashes);
  - Swartberg / Winelands CFOG `pan_64`;
  - the `s0_` Tankwa h2750 / DeHoop h2750 / Theewaters maps.
- They are worst at noise level LB (±10 % height moves the chosen level / scale). Each crash killed the whole run, so most frames never ran.
- **Fix (research-only copy `audit_1121/engine_regime` = engine_tiltpf2, run_local only):** such a frame is logged as `skipped_map` and excluded from scoring; the pipeline logic is unchanged. Runs relaunched as jobs 810876 / 810877.
- **Finding:** the engine dies on a frame whose altitude needs a map level that was not preprocessed. The 20 Nov 3 km lesson (L15) generalises. The final test's preprocessing must cover every level and scale reachable over 100-3,000 m **plus height-metadata error**, or the run loses frames, or crashes outright as here. Counts per regime are in the results table.

## Step 2 results: HyTES regime test (24 Nov)

Outputs:
- Jobs 810876 / 810877: 112 runs on engine_regime; 0 fatal crashes after the skip fix.
- `audit_data_1123/s2_regime.txt`: scores.
- `s2_failsheets.txt` and `regime_fail_*.jpg`: failing frames, inspected.

All results are degraded frames with the oracle 30 m DEM unless noted. Site-bootstrap 95 % CI over the 3-4 sites per regime.

**g20_tiltsel, true attitude (L0): loss per frame by class**

| Regime | Score [CI] | Position | Wrong | Fine / accept miss | Coarse miss | Matcher total | Median error |
|---|---|---|---|---|---|---|---|
| 2-3 km hilly | 0.762 [0.691, 0.874] | 0.200 | 0 | 0.037 | 0 | 0.037 | 38 m |
| **2-3 km flat** | **0.574 [0.330, 0.812]** | 0.151 | 0.013 | **0.242** | 0.021 | **0.276** | 33 m |
| 1-2 km hilly | 0.831 [0.778, 0.860] | 0.111 | 0.043 | 0.014 | 0 | 0.057 | 12 m |
| 1-2 km flat | 0.814 [0.624, 0.933] | 0.140 | 0 | 0.046 | 0 | 0.046 | 13 m |
| **< 1 km flat** | 0.791 [0.525, 1.000] | 0.043 | 0.033 | 0.078 | 0.056 | **0.167** | 5 m |

**Attitude / height noise** (score; position loss in brackets):

| Regime | L0 | LA tiltsel | LA gate20 | LB tiltsel | LB gate20 |
|---|---|---|---|---|---|
| 2-3 km hilly | 0.762 | 0.697 (0.257) | **0.733** | 0.477 (0.437) | 0.442 |
| 2-3 km flat | 0.574 | 0.522 | 0.517 | 0.305 | 0.290 |
| 1-2 km hilly | 0.831 | 0.754 | 0.744 | 0.560 | 0.460 |
| 1-2 km flat | 0.814 | 0.742 | 0.735 | 0.506 | 0.469 |
| < 1 km flat | 0.791 | 0.725 | 0.715 | 0.528 | 0.521 |

- From LA to LB the loss is almost all position: dev2-like noise costs 0.05-0.08, doubled noise 0.25-0.31.
- Degradation cost at 2-3 km, LA: clean 0.736 / 0.559 → degraded 0.697 / 0.522, i.e. -0.04.
- Mismatched DEM (±15 m), LA, hilly: tiltsel 0.705 / 0.740 vs gate20 0.745 / 0.743.
- **Descriptive only** (simulated IMU), but noted as a risk: **at 2-3 km hilly, tiltsel is below gate20 at LA** (-0.036; -0.040 with the mismatched DEM). Elsewhere it is equal or above (LB +0.01 to +0.10).
- Map-level skips: Hiller 42 of 60 frames (token L10 not preprocessed). At LB, 3-27 frames per regime.

**Failing frames looked at** (`regime_fail_*.jpg`):
- **DeHoop 25fe (2-3 km flat, 21 / 60 fail)** and **TheewatersBox23 (2-3 km flat, 37 / 60 fail):**
  - DeHoop: coast, sea and dune fields.
  - Theewaters: mountains with forest and shadows next to urban areas.
  - The thermal shows the large structures (coastline, dune-field edge, mountain-shadow pattern), but its appearance differs strongly from the optical map: inverted contrast on dunes, slope illumination in the map absent in thermal, low thermal contrast in forest.
  - One coastline frame is a clear shape the matcher still missed.
  - **A cross-modal appearance failure of the matcher** on synthetic HyTES thermal, with Sentinel-2 10 m maps (adequate at a 10-14 m matching gsd).
  - The same map type gives 0.92 at Tankwa 7a50, so the map source alone does not explain it.
- **Suffolk (< 1 km flat, 24 / 60 fail):** the Sentinel-2 map is **cloud-covered and 10 m** against a 1-2 m matching gsd at 300-500 m. **A map failure, not a matcher one**; Cartosat 0.28 m would not have it. Without Suffolk the < 1 km regime is 0.92 (Imperial 1.00, Bakersfield 0.85).
- **LosAngeles (1-2 km flat, 11 / 60 fail):** dense repetitive urban grid. The same ambiguity class as d1's unanswered frames: a matcher failure (fine / accept).
- Position loss at true attitude (0.15-0.20 at 2-3 km, median error ~0.9 sigma) includes label noise (stage-0 CFOG shift, ~1 px of a 10 m map) and 10 m map localisation. Not separable here.

## Step 4: decision (24 Nov)

**Rule:** matcher work goes next only if some regime at L0 loses >= 0.10 per frame to matcher classes and more than to position.

**Triggered in two regimes:**
- **2-3 km flat** (0.276 vs 0.151): a real cross-modal matcher failure (coast, dunes, mountain shadows), carried by two of four sites.
- **< 1 km flat** (0.167 vs 0.043): carried by Suffolk's cloudy 10 m map, so **a map artefact**, not a matcher target. **Excluded on inspection.**

**The selection metric cannot discriminate yet:** with 3-4 held-out sites per regime, the site-bootstrap CI is 0.08-0.48 wide (2-3 km flat [0.330, 0.812]). +0.01 is unresolvable. **By rule, this metric is not used to choose a matcher.**

**What limits us now:**

| Regime | Limit | Confidence |
|---|---|---|
| Final camera above 1 km (dev2) | pose: per-frame attitude, up to +0.064; the < 350 m bias, +0.03, cross-frame | high, measured |
| HyTES at every height with dev2-like IMU noise | pose: L0 → LA -0.05 to -0.08 | high on synthetic |
| Low-altitude cluttered / repetitive scenes (d1, LA urban) | matcher (fine / accept) | high on d1 |
| 2-3 km cross-modal scenes (coast / dunes / mountains) | matcher | medium: 2 synthetic sites |
| Any height | **map preprocessing must cover every level the altitude range + height error can reach**, else frames are lost or the run dies | high |

**Proposed next work** (each needs your go-ahead):
1. **Pose (largest measured lever):** per-frame attitude at 1-3 km.
   - Start from the MAP pose lead below 1 km (dev2 +0.02 there) and the 2-3 km hilly tiltsel risk above.
   - Cheapest test: a replay on the dev2 dumps + d1 dumps + the HyTES regime logs at LA, with the rules as before.
2. **Map preprocessing coverage (robustness, no accuracy claim):** preprocess every level reachable for 100-3,000 m ± 15 % height error, and make a missing level non-fatal in the product engine (degrade to the nearest level).
   - Test: rerun the Hiller / LB skips. Rule: 0 skipped frames, d1 / dev2 unchanged.
3. **Matcher, only after the metric exists:**
   - Target: 2-3 km cross-modal scenes and low-altitude repetitive clutter.
   - First build a selection set that can resolve +0.01: about 20+ held-out sites per regime. That needs maps for more held-out HyTES lines (hif_best's 778 map-less lines; a fetch, your OK) plus city1. Measure its noise first.
   - Only then train. Candidate: the cstk recipe with boson + Thermal-UAV, height-gated, and dev2 / d1 as vetoes.
   - The height-gated cstk under tiltsel already gives d1 +0.0048 (just under the bar), which shows the effect is real but small.

## hif_merged audit (24 Nov; `ft_code/audit_data/hifmerged_audit.py` → `audit_data_1123/hifmerged_audit.txt`)

**What it is** (`/scratch/yashm.iitp/hif_merged`, built 13 Nov by stanishq.iitp with `merge.py`):
- **94,514 symlinks** into `ideaforge_hytes_finetune` (the 128k superset), sorted into 8 land-cover folders, each with a `metadata.csv`, plus `splits.csv`.
- **No image or value changed**: 0 differences vs the 128k manifest; all symlinks resolve; images uint16 320x256.
- **Content:** = all 33,633 `hytes2boson_out` frames + the 60,881 `hif_final` frames that passed the flat / streak check (`hif_final/audit_a3`).
- **`quota_selected`:** 59,171 frames also in the terrain x height quota selection.

**What it leaves out of the 128k:** 33,943 frames:
- all 29,873 `new` frames;
- 4,070 hif_final frames that failed the flat / streak check.

**So:**
- no 100-300 m frames at all (6,681 left out; hif_merged starts at about 300 m);
- 9,578 fewer 300-500 m frames.

**Truth:** the raw HyTES position, **not corrected**. Stage-0 measures the map shift on these frames at median 22.6 m, p90 75 m.

**Labels, as stage-0 judges the same frames:**

| Status | Frames |
|---|---|
| verified | 31,615 |
| line | 23,302 |
| none (segment failed) | 39,024 |
| outlier | 573 |

Only a third are training-grade by the stage-0 rule.

**Maps:** Sentinel-2 10 m for 59,065 frames, NAIP for 35,449.

**Water and sea:** the Water_Wetland folder holds 7,461 frames. Several sea / tight-map sites (JeffersonTX, PtConceptionCA, Parma, Padua, ...) are still in it. hif_fine_v1 and Merged-Split later dropped them.

**Splits: the team's own, by site name.**
- Train 38 sites (86,441 frames), val 3 (4,535), test 4 (3,538: GrandBlanco, NSanJacinto, PtConceptionCA, TrevisoIT).
- No distance clustering: the closest sites across splits are 29.5 km apart (Padua / Treviso).
- The three spellings of the Pettenberg / Plettenberg box are not merged.
- **It disagrees with stage-0:**
  - hif_merged train holds 15,109 stage-0 dev frames and 7,787 stage-0 test frames: Swartberg, Winelands, HillerMountains, TheewatersBox23, Ferrara, LosAngeles, Imperial, Agulhas, CanyonLands, MeteorCrater, YoloCA, ControlledRelease.
  - Its test holds 2,645 stage-0 train frames (GrandBlanco, NSanJacinto).

**How it relates to what was done after it:**

| Set | Built | Relation to hif_merged | Truth |
|---|---|---|---|
| hif_merged | 13 Nov | | raw |
| hif_fine_v1 manifest | 13 Nov | 48,788 rows: subset, water > 20 % and HytesTestBoxZA removed, own 10 km site split | raw, flagged |
| stage-0 (labels_v2, splits) | 15 Nov | the full 128k (incl. the `new` frames) re-measured per frame by CFOG; 66 site clusters >= 18.6 km apart | **corrected per frame; only verified frames used** |
| Merged-Split hif part | 21 Nov | 78,058 = hif_merged minus water and tight-map sites, + Thermal-UAV + boson | corrected per line (18 Nov offsets); 12,413 unmeasured |

**Consequence:**
- Any model trained on hif_merged's train split has seen the sites of our own-dev HyTES sets and of the 24 Nov regime test. That test used stage-0 dev / test sites, which are hif_merged train.
- Models from this audit trained on stage-0 verified labels only, so they are clean.
- **hif_merged should not be used for training or evaluation in this pipeline as it stands:** raw truth (median 23 m off), a third without usable labels, water / tight-map sites, and splits that leak into stage-0's held-out sites.

## hif_best audit (24 Nov; `ft_code/audit_data/hifbest_audit.py` → `audit_data_1123/hifbest_audit.txt`)

**What it is:** a new set of HyTES renders (Nov 21-24, still growing) made with the same hytes2boson renderer.

**How it was made:**
- Rendered from the gap-filled mosaics (`ideaforge_mosaics1204/mosaics_filled`).
- Grid / heading pose sampler (`render_grid.py`).
- `ss 3`, frame valid >= 0.999.
- **The per-line map offset applied at render time:** 562 of 582 configs non-zero, median 9 m, p90 34 m. Registration: corrected 11,931, low_conf 78, unmeasured 123.
- Ray-cast onto the HyTES height layer: real parallax (Spearman +0.84 with relief, 23 Nov).
- QC gates passed on every checked frame: valid fraction, GT reprojection about 1e-10 px, counts in the dev range.

**Size, now:**
- 892 line folders, 652 with frames; **12,132 frames**. My 22 Nov count of 827 / 9,476 is outdated; the set grew.
- Of these, 2,668 are frames copied from hif_merged (tier "old", `_hm_*`).
- A `Mountain/frames` subset of 2,302 frames has 2 km relief above a threshold (`_mountain/frame_relief.csv`: relief over 2 km p50 40 m, p90 296 m; 33 % above 100 m).

**Coverage:**

| | |
|---|---|
| Height | 357-2,684 m, median 637 m. 300-500 m: 3,380; 500-1,000 m: 4,913; 1,000-1,500 m: 2,225; 1,500-2,000 m: 500; 2,000-2,500 m: 966; 2,500-3,000 m: 148. Weighted low: **no frame under 357 m** |
| Frames per line | median 12, many lines with 1-2 |
| Pitch / roll | p90 12 / 4.5 deg |
| Day / night | day 7,081, unknown 5,046, **night 0** |

**Sites:** 83.
- **29 not in stage-0 at all** (2,610 frames): DeathValley, Emery UT, Garfield CO, Esmeralda NV, Stromboli, Vulcano, Visp CH, Siena / Pisa / Venice / Rosignano IT, Milton Keynes GB, Bakersfield-area oil fields, ...
- The rest are stage-0 train (6,595 frames), dev (1,740) and test (1,187).

**Maps: the main gap.** Only **37 of 615 rendered lines** have a satellite map in the 128k (`sat/`). The other about 578 lines, including all 29 new sites, have no paired map, so they cannot be trained on or evaluated without fetching maps.

**Labels:** truth = renderer pose + the line offset. No per-frame stage-0 CFOG check has been run on hif_best; such a check also needs a map.

**How it differs from what was done before:**

| | 128k / stage-0 (15 Nov) | hif_merged (13 Nov) | hif_best (Nov 21-24) |
|---|---|---|---|
| Frames | 128,457 (39,999 verified) | 94,514 (subset of the 128k) | 12,132 new renders |
| Truth | per-frame CFOG-corrected (verified) | raw, about 23 m off | per-line offset applied at render (median 9 m) |
| Map paired | yes, one per segment | yes | **37 of 615 lines only** |
| Heights | 284-2,883 m | 300-3,000 m | 357-2,684 m, weighted to 300-1,000 m |
| New sites | | | 29 (Death Valley, volcanoes, Alps, Italy, UK, ...) |
| Relief | mixed | mixed | explicit mountain subset (2,302 frames) |
| Night | none | none | none |
| Sampler | random poses | | grid x heading, gap-filled mosaics |

**Use:**
- As it stands, hif_best adds **new ground and terrain (mountains, volcanoes) but no map**.
- It is the source the 23 Nov plan pointed to for a larger held-out selection set (about 20+ sites per regime) and for 2-3 km cross-modal training data.
- That needs maps for its lines (a fetch, your OK) and a stage-0-style CFOG label check before any use.
- Its 2-3 km coverage is thin (1,114 frames above 2 km).

## hif_best: pairs available from maps already on PARAM (24 Nov)

Rule, written before the run: a frame counts as pairable if one existing satellite map contains the square at its centre ± R
(R = 1.5 × the half-diagonal of the nadir footprint + agl·tan(tilt)) and at least 95 % of that square is valid. The test is geometric, over all
745 map rasters on PARAM (the 128k / test / val sat, post-midterm sat, maps_pan, coarse_conf, fine_retrieval refs, eval maps), not a line-id match.
Script: `ft_code/audit_data/hifbest_mapcov.py`. Output: `audit_data_1123/hifbest_mapcov.txt`. Per-frame list: `audit_data_1123/hifbest_pairable.csv`.

- **8,269 of 12,132 frames are pairable** (388 of 615 lines). The finest map is used per frame.
  - 2,555 of these are the copies from hif_merged ("old" tier), which are already 128k frames.
  - **5,714 are new renders** (356 lines).
- **Map resolution of the pairable frames:** 1 m 2,067; 2 m 2,556; 3 m 89; **10 m 3,557** (2,484 of them below 1 km, where 10 m is too coarse to be useful).
  - At 1–3 m: 4,712 frames. By height: below 500 m 2,459; 500–1,000 m 735; 1–2 km 1,102; 2 km and above 416.
- **Height bands (pairable / all):**
  - below 500 m: 2,465 / 3,380;
  - 500–1,000 m: 3,213 / 4,913;
  - 1,000–1,500 m: 1,165 / 2,225;
  - 1,500–2,000 m: 437 / 500;
  - 2,000–2,500 m: 869 / 966;
  - 2,500–3,000 m: 120 / 148.
- **Sites:** pairable frames are almost all on old ground.
  - Grosseto 2,322, Feedlots 593, the AlisoCanyon lines about 910, Bakersfield-area oil fields about 500.
  - The site parser marks AlisoCanyonN*, Belridge, TargetArea2 and others as "new", but these are naming variants of known HyTES sites.
  - **Of the 29 genuinely new sites, only EsmeraldaNV (29 frames) has a map.** Death Valley, Emery, Garfield, Stromboli, Vulcano, Visp, Siena, Pisa, Venice and the others have none.
- **Mountain subset:** 894 of 1,151 rows in mtn_list are pairable (2 m 524, 1 m 219, 10 m 151). 564 of them are the hif_merged copies.
  - (The script's own Mountain line printed 0 because of a naming mismatch; the count here comes from mtn_list.)
- **Partly covered:** 622 more frames have their centre inside a map, but the footprint is not fully covered or not valid.
- **Not checked:** the labels against these maps. The maps come from the 128k pipeline; hif_best truth carries its own per-line offset. A CFOG check per frame is still required before any pair is used.

## hif_best: how many frames can be paired with maps already on PARAM (24 Nov)

Rule (written before the run): a frame is pairable if one existing satellite map contains the square centre ± R, where R is 1.5 × the half-diagonal of the nadir footprint plus agl·tan(tilt), and at least 95 % of that square is valid in a decimated read. The search covers 745 maps: the 128k sat, test and val maps, post-midterm sat, sat_small and naip_holes, model_train maps_pan, coarse_conf maps, fine_retrieval refs and eval maps. The match is by geometry, not by line id. Script: `ft_code/audit_data/hifbest_mapcov.py`. Per-frame list: `hif_fine_v1/audit_data_1123/hifbest_pairable.csv`.

| | frames | lines | sites |
|---|---|---|---|
| all hif_best | 12,132 | 615 | 76 parsed |
| pairable (any map) | 8,269 | 388 | 55 |
| pairable on a map of 3 m or finer | 4,712 | 153 | 40 |

- Best map resolution for the pairable frames: 1 m 2,067; 2 m 2,556; 3 m 89; 10 m 3,557. All of Grosseto (2,322) is 10 m only.
- Heights of the frames on maps of 3 m or finer: below 1 km 3,194; 1–2 km 1,102; 2–3 km 416.
- Mountain list (mtn_list.csv has no header row): about 895 of 1,151 are pairable. The "0" in the script output is a path bug: Mountain/frames does not exist.
- Site parsing: the copied-from-hif_merged lines parse as "hm". Of the 2,859 "new site" frames on maps of 3 m or finer, 1,914 are hm, so about 945 are on genuinely new sites.
- Caveats: labels have not been CFOG-checked. The maps are NAIP or Sentinel-class products, not 0.28 m Cartosat PAN.
