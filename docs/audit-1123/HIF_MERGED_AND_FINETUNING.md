# hif_merged: what it is, what it can train, and a fine-tuning plan

13 Nov 2026. Read-only inspection of `/scratch/yashm.iitp/hif_merged` on PARAM Rudra over the existing SSH control socket. Nothing on the cluster was changed or run beyond `ls`, `cat` and one pandas script over the metadata CSVs (copied to `/tmp/hif_prof_ro.py` on the login node). No GPU job was run. Numbers come from the dataset's own metadata, its README, and the team's earlier label checks in `fine_retrieval_fine_tuning/pairs_*/*/calib.json`.

## 1. What the dataset is

`hif_merged` is a view (symlinks plus CSVs) over `/scratch/yashm.iitp/ideaforge_hytes_finetune`, built by `merge.py`. It is the union of the older `hytes2boson_out` frames (33,633) and a terrain-by-height balanced selection of the newer `hif_final` render (25,538).

| Property | Value |
|---|---|
| Frames | 59,171 synthetic thermal frames, 320 x 256, 16-bit, rendered from HyTES airborne LWIR through the d1 camera model (fx 200.27, lens distortion baked in) |
| Layout | 8 terrain folders (`images/` + `metadata.csv`), plus `splits.csv` |
| Sites / flight lines | 45 sites, 83 lines (US south-west, South Africa, Italy, France). No India |
| Height above ground | 357 to 2853 m, median 1288 m. **Nothing below 350 m** |
| Height bands | 300-500: 7,807; 500-1000: 12,059; 1000-1500: 11,990; 1500-2000: 10,480; 2000-2500: 9,391; 2500-3000: 7,444 |
| Reference maps | 83 maps, R, G, B, NIR. NAIP (1 to 3 m, 8-bit) for 24,851 frames; Sentinel-2 L2A (10 m) for 34,320 frames. **No panchromatic, nothing near 0.28 m** |
| Reference by height | 300-500 m is all NAIP; 2500-3000 m is all Sentinel-2; above 1500 m about 90 % Sentinel-2 |
| Pose | Tilt median 6.7 deg, up to 18 deg; heading uniform; metadata is exact (no noise) |
| Time of day | All daytime (07:00 to 16:00 local solar); 24 % of frames have no time |
| Rendering | No upsampling (every frame is rendered at or near the HyTES native height); valid area at least 95 % |
| Thermal contrast | Scene standard deviation 0.34 to 12.5 K, median 3.2 K; 5 % of frames under 0.84 K |
| Split | By whole site: train 54,351 (38 sites), val 3,180 (3 sites), test 1,640 (4 sites) |

The sample sheet (`ideaforge_hytes_finetune_tile8/tile8_new.jpg`) shows frames with real structure (roads, field boundaries, relief, buildings) against the RGB maps, with visible seasonal and land-use differences between the two. That time gap is realistic for the contest.

## 2. Problems that must be fixed before it is used

### 2.1 The train split contains the team's held-out evaluation flights

These lines are in `split = train`, and each is a scene of the "held out" benchmark that produced the 0.622 figure:

| Line in hif_merged (train) | Frames | Benchmark scene |
|---|---|---|
| MeteorCrater_20150427t171046 | 1,647 | MeteorCrater |
| 20190501t210017_YoloCA | 1,515 | YoloCA |
| ControlledRelease_20150428t191950 | 1,547 | ControlledRelease 0428 |
| 20231109t121336 and 121532_AgulhasBox5ZA (plus 3 more Agulhas lines) | 4,072 | both Agulhas scenes |
| 20231108t114246_HytesTestBoxZA | 1,648 | HytesTestBoxZA |
| CanyonLands_20140703t172752 | 1,642 | CanyonLands |

The earlier team rule (`fine_retrieval_fine_tuning/README.md`) was that ControlledRelease, MeteorCrater, BrazoriaTX and AgulhasBox5ZA never get training pairs. Training on this split as it stands would leave no independent real-thermal benchmark.

### 2.2 The val and test splits cannot judge altitude

- Val has nothing above 1000 m.
- Test has 445 frames at 1000-1500 m and nothing above.
- Everything from 1500 to 3000 m (27,315 frames) is train only.

### 2.3 The ground-truth position is not registered to the maps

The team's own label checks measured the offset between HyTES georeferencing and the map, per line:

| Map | Lines checked | Systematic offset | Scatter after removing it (MAD) | Sigma at that height |
|---|---|---|---|---|
| NAIP | 8 | 5.6 to 32 m (four lines above 20 m) | 2.5 to 7.7 m | 10.6 to 20.5 m |
| Sentinel-2, South Africa | 6 | 57 to 81 m | 13 to 34 m | 24 to 41 m |

Of the six Sentinel-2 lines, three were marked "inconsistent" and two "unverified". Per-line scale ranged 0.988 to 1.035 and rotation up to 0.75 deg.

`hif_merged` carries raw `lat_gtruth` with no offset column, so the labels are biased by up to 1.5 sigma on NAIP lines and 2 sigma or more on the South Africa lines. Only 14 of the 83 lines were ever checked.

### 2.4 Effective sample size is small

59,171 frames come from 83 flight lines, and six sites hold 43 % of them. Frames from one line overlap heavily. Statistics and sampling should be per line, not per frame.

### 2.5 Domain gaps to the contest

- Reference: RGB + NIR at 1 to 10 m against 11-bit PAN at 0.28 m.
- Sensor: one fixed camera model, exact metadata, daytime only.
- No frames at 100 to 350 m, which is all of d1.

## 3. What it can and cannot be used for

| Use | Verdict | Why |
|---|---|---|
| Coarse retrieval above 1000 m (fusion weights, token LoRA, descriptor heads) | **Best use** | 39,305 frames at 1000 m and above, the band where retrieval fails (132 of 144 unanswered frames). A 20 to 70 m label error is small against a 128 m hit radius. |
| Calibrating the accept decision | Good, after re-splitting | Many sites and terrains, including low-contrast frames; impostors can be made by removing the true place. |
| Fine matcher training | Only on a cleaned subset | Needs labels good to about 1 pixel at the matching scale. Usable: NAIP lines after per-line and per-frame label refinement. Sentinel-2 pairs only where the matching scale is 6.7 m/px or coarser (about 2000 m and above), as the team already ruled. |
| Evaluation ladder for altitude | Yes, after a new split and offset correction | It is the only large real-thermal source above 350 m. |
| Low altitude (100 to 350 m) | No | No frames. Thermal-UAV and s250's data cover this. |
| Night | No | No night frames. |

## 4. What the earlier fine-tunes already established

- **Training all layers on HyTES pairs destroys the matcher.** In the 5 Nov runs the training loss fell steadily while d1 accuracy went 0.648 (29 wrong) at step 1500, 0.342 at 3000, 0.134 (133 wrong) at 6000. The best checkpoint was always the end of the frozen-backbone phase.
- **More inliers is not better separation.** The pan fine-tunes raised true-tile inliers (median 43 to 72 / 80) and still added wrong answers.
- **The recipe that worked (s250):** backbone frozen, coarse transformer only, learning rate 1e-5, real impostor pairs in every batch, labels from two independent matchers agreeing within 4 m, checkpoint chosen by an impostor rule written in advance. It was trained at 100 to 119 m only, and is worse than stock above 160 m.
- **RoMa** recovers more failing frames (41 % / 61 % against 24 % / 35 %) but is too heavy for the Orin and has no usable inlier threshold. It is useful as a label source, not as a runtime matcher.

## 5. Experiments, in order

### E0. Repair the data (prerequisite, CPU only)

1. **Re-split by site.**
   - Remove every benchmark site from train (MeteorCrater, YoloCA, ControlledRelease, all AgulhasBox5ZA lines, HytesTestBoxZA, CanyonLands), or formally retire those scenes as a benchmark.
   - Build a new blind test that spans height. Candidates that are single-line sites: JeffersonTX (2210 to 2443 m, NAIP), HillerMountains (1566 to 1731 m, NAIP), SwartbergBox7ZA (2526 to 2790 m), CederbergBox8ZA (1459 to 1612 m), PaduaIT (967 to 1102 m), plus the current test sites.
   - Do not look at per-frame results on the blind set until a change is frozen.
2. **Label audit on all 83 lines.**
   - Run the existing check (offset, rotation, scale, MAD per line) on every line.
   - Store corrected truth columns.
   - Drop or quarantine lines that come out inconsistent.
3. **Per-frame label refinement for matcher training.** The s250 method: accept a frame's label only where stock LoFTR and RoMa agree within a few metres.
4. **Simulated PAN references.** Build one-band 11-bit maps from R, G, B, NIR with CartoSat-3's 0.45 to 0.9 micron response. `fine_retrieval_fine_tuning/export` already holds this format for the older lines.
5. **Sampling.** Weight by line and by height band, not by frame.

### E1. Retrieval at altitude (largest expected gain from this dataset)

1. No training: sweep the fusion weights, K and depth by height band on train sites, and test on the blind sites. The fused list is currently below the structural ranker alone at altitude (0.688 against 0.726), and BoQ + MegaLoc find 2 %.
2. Then train the token LoRA and the descriptor heads with a site split. The current LoRA shows no measurable gain, and one retrieval head was trained with d1 photos.
3. Judge by top-5 hit rate on the blind sites and by end-to-end score. Use offset-corrected truth.

### E2. Matcher fine-tune, version 3

Keep the s250 recipe and change the data and the selection:

- **Data.** Refined-label NAIP pairs across matching scales 1.5 to 8 m/px, mixed with the Thermal-UAV low-altitude pairs so one checkpoint covers 100 to 3000 m. Sentinel-2 pairs only at 6.7 m/px and coarser.
- **Inputs exactly as at run time.** Undistort, rectify to north-up, render at the matching scale, and use full-footprint centred windows (the window fix in the fine-matcher report). Train and test must see the same geometry.
- **Perturbation.** Scale within 10 %, rotation within 5 deg, attitude within 2 deg on the query. The real camera shows a 7 % scale bias and the organisers say metadata is imperfect; s250 saw none of this.
- **Negatives.** Retrieval-mined wrong places in every batch.
- **Schedule.** Backbone frozen throughout, coarse transformer only, learning rate 1e-5, at most 1000 steps, a checkpoint every 250, three seeds.
- **Selection.** By impostor separation on the blind sites, with the rule written before the numbers, never by training loss or inlier count.
- **Variants to compare.**
  - a. one checkpoint for all heights against a low and a high checkpoint switched on matching scale (same architecture, no run-time cost);
  - b. LoRA or adapter on the coarse transformer against full coarse fine-tune (`tools/ft_s250_lorabn.sh` exists);
  - c. start from stock against start from s250.

### E3. Fine-head training for precision

After E2, train only the fine (sub-pixel) head on the tightest labels (frames where the two-matcher agreement is under about 1 px). This targets the +6 band, which holds 30 to 39 % of answers above 350 m. The fine head has never been trained. Stop if the label audit shows the remaining scatter is above about 1 px at the matching scale: the labels would then be the limit.

### E4. Decision calibration

Fit the agreement-based accept score (the fine-matcher report's change 3) on train sites, set the cut per height band with Learn-then-Test on validation sites, and confirm on the blind sites. Use impostor frames built by masking the true place out of the map.

### E5. Metadata-noise evaluation

Because the metadata here is exact, this set can measure what noise costs: inject heading, height and attitude error at query time and report the loss per height band, with and without the re-render pass. This is evaluation, not training.

### E6. Reference-domain check

Run the frozen pipeline on the same frames against (a) the RGB grey map, (b) the simulated PAN, (c) PAN degraded to 11-bit and resampled. If (b) and (c) cost points, add PAN-like photometric augmentation of the map side to E2.

## 6. What I would not do

- Train all layers or unfreeze the backbone.
- Select checkpoints by training loss or by inlier counts.
- Use raw `lat_gtruth` as a matcher label.
- Use Sentinel-2 pairs below 6.7 m/px matching scale.
- Report the current `test` split as held-out evidence for altitude.
- Train on the benchmark lines and still quote the 0.622 held-out figure.

## 7. Not checked

- I did not open the frames or maps in bulk; image quality is judged from one eight-pair sample sheet and the metadata.
- Registration figures cover 14 of 83 lines and come from the older `hytes2boson` frames; the newer `hif_final` lines are unmeasured.
- Whether the render uses terrain height or flat ground was not verified.
- No training or evaluation was run.
