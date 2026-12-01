# End-term best (1 Dec 2026)

Branch `endterm-best`, built on MVP_Orin `dem-integration` @ 8ffb519, which includes `mvp_endterm` / `final-dance`.

**Config:** `current_best/engine/tools/param/arms/endterm_best.json`. It is our current best `g20_tiltsel_hs_f150_s1500` with two of MVP_Orin's additions switched on: their **abstention preset** and **coarse adapter W**.

> **Neither MVP_Orin addition earned its place.** The abstention preset fails its test too. On accuracy it is about neutral; what it really costs is time:
> - With it, our current best scores dev2 + d1 pooled **−0.0039 [−0.0103, +0.0029]** (11 frames better, 18 worse).
> - **Much of that loss comes from the time limit, not the rules.** The preset makes the fine stage 1.6–1.8× slower on the L4 (dev2 median 3.5 → 6.2 s; coarse-stage time is unchanged, so the hardware was comparable). Frames that then miss the 27 s deadline lose their answer: −20 points on dev2, −30 on d1.
> - **The rules themselves are mixed.** On dev2, ivw4 position averaging costs 27 points while the rescue gains 10. On d1 they gain 8 + 20. Without the deadline losses the preset would be roughly neutral pooled (about +0.001).
> - **The Orin NX is slower than an L4**, so on the target hardware the time cost will matter more, not less.
>
> This config (both additions on) against our current best without either: pooled +0.0018 [−0.0087, +0.0149], 28 better / 29 worse, i.e. **no difference**.
>
> On this evidence the simplest config, **`endterm_ours_no_abstention.json`**, is as accurate and clearly faster. It is our current best plus the per-frame reset, without the abstention preset or W.
> The two additions stay on in `endterm_best.json` only because they were requested. See 2.3.

> **W is ON in this config, but it did not earn its place.** On dev2 + d1 pooled it gains +0.0057 [−0.0038, +0.0188] (24 frames better, 18 worse, 0 new wrong). The lower end of the interval misses the rule fixed before the runs (CI low > −0.002), so W is **not a demonstrated improvement**. It is not a demonstrated loss either. W also needs the stock DINOv2 token store at preprocessing time, which is extra preprocess time and storage. To ship without it, use `endterm_best_w_off.json`.

## 1. What is in it

| Part | Source | Setting |
|---|---|---|
| Pose layer: 3D tilt on GLO-30 without the gate, per-frame fusion weight, DEM-vs-plane selection, 20 m height gate, DEM height on the ray | ours (`g20_tiltsel`) | unchanged |
| Matcher: MINIMA-LoFTR adapter `cs250_d2ns` s1500 below 1 km, frozen s250 at and above | ours | `s250` slot = `cs250_d2ns_s1500.ckpt`, `NADIR_ADAPTER_MAX_ALT=1000` |
| Accept bars ×1.50 below 1 km, and the second-pass bar fix | ours | `NADIR_LOWALT_THR=1.50:1000` |
| Per-frame reset of the candidate-time estimate (end-term rule: no state from one frame to the next) | ours | `NADIR_LCS_PER_FRAME=1` |
| Abstention preset: corro_safe rescue, second rescue, coarse consensus, ivw4 position (`configs/switch_v4.json`) | MVP_Orin `mvp_endterm` | on |
| Coarse adapter W: photo-side DINOv2 LoRA on the stock token store | MVP_Orin `mvp_endterm` | **on** (`coarse_photo_lora` 3d2b9e4a, `maplora: none`, `last_answer_z` 6.1) |
| Offline DEM: `tools/dem_fetch.py` → `models/dem` → preprocess `dem/` stage → found at start-up | MVP_Orin `dem-integration` | no `dem_dir` in the arm |
| Portable model paths: a bare file name resolves to `models/`; the adapter's base is checked to be s250 | this branch | `NADIR_SWAP_BASE=minima_loftr_ft_s250.ckpt` |

**Code changes on top of `dem-integration`:** 6 files, +91 / −3, all switches default off.

| File | Change |
|---|---|
| `fine_bs/nadir/ir_engine.py` | 1 km adapter switch; second-pass bar fix |
| `fine_bs/scripts/swap_bb.py` | `BYPASS` flag |
| `nadirx/fine.py` | per-frame reset |
| `nadirx/config.py` | `model_path` / `swap_base` |
| `nadirx/pipeline.py` | s250 hash check on the adapter base |
| `tests/test_model_paths.py` | tests for the path fix |

**Models needed in `models/`:** `cs250_d2ns_s1500.ckpt` (sha256 8c0406dc…) and `minima_loftr_ft_s250.ckpt` (ea5c4b05…), plus the usual coarse weights. W ships in `engine/weights/coarse_photo_lora.pt`. **Preprocess** with `--tokens-variants maplora,stock`, because W reads the stock store.

## 2. Results on d1 and dev2

**Setup:** all runs on Modal L4 GPUs, 500 frames per set, 27 s budget, paired on identical frames and stores.
- **dev2:** prior drawn up to 5 km from the truth. Store `full_v/eval/maps_extra/dev2_stock`, built from the organisers' tile.
- **d1:** its own `lat_sc` priors. Store rebuilt on 1 Dec with this engine from the original d1 0.5 m map (sha256 41e3375c…), because the PARAM copy had been emptied.
  - **Caveat (1 Dec, later):** that 0.5 m map is not the raw delivery. It is an 8-bit copy that was already stretched and cropped, so this store was stretched twice. `tools/modal/w_modal.py::prep` now builds d1 from the raw 0.28 m mosaic (sha256 41ac08d5…), as the contest run does; the d1 numbers in this file predate that. On PARAM the same change moved g20_tiltsel 0.9388 → 0.9404 and the MVP_Orin final pipeline 0.9272 → 0.9364 (no change excludes 0).
- **Intervals:** 1 km-cell cluster bootstrap, 4,000 resamples.

### 2.1 This config, and W on vs off

| Set | `endterm_best` (W on) | W off | Difference [95 % CI] | Better / worse | Wrong (on / off) |
|---|---|---|---|---|---|
| dev2 | **0.8730** | 0.8712 | +0.0018 [−0.0078, +0.0114] | 16 / 13 | 0 / 0 |
| dev2 below 1 km | 0.9243 | 0.9191 | +0.0052 [+0.0000, +0.0074] | 4 / 0 | 0 / 0 |
| dev2 at or above 1 km | 0.7901 | 0.7937 | −0.0037 [−0.0263, +0.0213] | 12 / 13 | 0 / 0 |
| d1 | **0.9412** | 0.9316 | +0.0096 [−0.0044, +0.0325] | 8 / 5 | 0 / 1 |
| **dev2 + d1 pooled** | | | **+0.0057 [−0.0038, +0.0188]** | 24 / 18 | 0 new wrong |

**W verdict: FAIL** (rule: gain > 0, CI low > −0.002, 0 new wrong).
- **Speed:** median 6.9 s with W vs 7.5 s without on dev2, and 8.1 s for both on d1. Frames over 30 s on the L4: 2 vs 6 (dev2), 0 vs 0 (d1).

### 2.2 Our matcher side vs MVP_Orin's

Laptop RTX 4060, dev2 500 frames, the audit dev2 store, W off for both.

| | Merged (this config, W off) | MVP_Orin's `g20_best` settings (s250 everywhere, no switch, no per-frame reset) | Difference [95 % CI] |
|---|---|---|---|
| all | 0.8814 | 0.8788 | +0.0026 [−0.0027, +0.0093] |
| below 1 km | 0.9159 | 0.9149 | +0.0010 [−0.0082, +0.0068] |
| at or above 1 km | 0.8257 | 0.8204 | +0.0052 [+0.0000, +0.0183] |

- 0 wrong in both. 7 frames better, 5 worse.
- **Both runs used our merged engine.** The right column is MVP_Orin's settings, not their exact engine. One difference is live: our second-pass bar fix applies even without the ×1.50 bars, so a second-pass candidate ranked beyond the engine's top-k needs the fallback bar (188 inliers) instead of 145.
- **The adapter's gain below 1 km is much smaller here** (+0.0010) than the +0.0116 measured on PARAM without the abstention preset. The setups differ (laptop vs A100, with vs without the preset), so the cause is not established.

### 2.3 With vs without the abstention preset (W off in both)

Same setup as 2.1. "Merged" is `endterm_best_w_off.json`; "ours" is `endterm_ours_no_abstention.json`: the same engine and settings without the preset's 16 keys.

| Set | Merged (abstention on) | Ours (abstention off) | Difference [95 % CI] | Better / worse | Wrong (merged / ours) |
|---|---|---|---|---|---|
| dev2 | 0.8712 | **0.8786** | −0.0074 [−0.0150, +0.0072] | 5 / 13 | 0 / 0 |
| dev2 below 1 km | 0.9191 | **0.9317** | −0.0126 [−0.0180, +0.0000] | 1 / 11 | 0 / 0 |
| dev2 at or above 1 km | 0.7937 | 0.7927 | +0.0010 [−0.0162, +0.0222] | 4 / 2 | 0 / 0 |
| d1 | 0.9316 | 0.9320 | −0.0004 [−0.0057, +0.0042] | 6 / 5 | 1 / 1 |
| **dev2 + d1 pooled** | | | **−0.0039 [−0.0103, +0.0029]** | 11 / 18 | 0 new wrong |

**Abstention preset verdict: FAIL** (same rule as W).

| Time per frame | Merged dev2 | Ours dev2 | Merged d1 | Ours d1 |
|---|---|---|---|---|
| median | 7.5 s | **4.8 s** | 8.1 s | 7.1 s |
| p95 | 13.6 s | 7.7 s | 26.7 s | 26.9 s |
| frames ≥ 26 s | 22 | 17 | 49 | 29 |
| over 30 s | 6 | **0** | 0 | 0 |
| median, coarse stage | 0.86 s | 0.78 s | 3.60 s | 4.16 s |
| median, fine stage | 6.18 s | **3.48 s** | 4.56 s | **2.90 s** |

The extra time is all in the fine stage, where the preset computes extra candidate positions for its rules. The coarse stage, which the preset does not touch, takes the same time in both runs, so the difference is the preset and not the container hardware.

**Where the difference comes from:** every frame that scores differently, by cause.

| Cause | dev2 | d1 |
|---|---|---|
| ivw4 moves a fine answer to another band (better / worse for merged) | 4 / 11 (−27 points) | 4 / 2 (+8 points) |
| `corro_safe` rescue answers a frame ours leaves unanswered (each +10) | 1 (+10) | 2 (+20) |
| Merged misses the 27 s deadline on a frame ours answers (each −10) | 2 (−20) | 3 (−30) |
| **Total** | **−37 = −0.0074** | **−2 = −0.0004** |

- **Frames answered:** merged 480 vs ours 482 on dev2, 472 vs 473 on d1. The preset does not answer more frames.
- **No wrong answers came from either side.**
- **The frames merged leaves unanswered are all deadline timeouts.**
  - Under the preset they end at 26.8–31.1 s and fall back to `fallback_guess`, `flat_guard` or `coarse_guess`.
  - Without it, the same frames are answered, with total times of 24.6–27.3 s: close to the limit themselves.
  - On faster hardware these frames would likely be answered either way. On the Orin, more frames would fall on the wrong side of the limit.

### 2.4 The final pick: this config against the simplest one

`endterm_best.json` (abstention + W) vs `endterm_ours_no_abstention.json`, pooled dev2 + d1: **+0.0018 [−0.0087, +0.0149]**, 28 better / 29 worse, 0 new wrong. Accuracy is the same; the simpler config is faster. Absolute scores:

| | dev2 | d1 |
|---|---|---|
| `endterm_best` (abstention + W) | 0.8730 | 0.9412 |
| `endterm_best_w_off` (abstention) | 0.8712 | 0.9316 |
| `endterm_ours_no_abstention` | **0.8786** | 0.9320 |

Raw readouts: `engine/tools/modal/abst_dev2.txt`, `abst_d1.txt`, `abst_pooled.txt`, `final_vs_ours.txt`.

### 2.5 End-term rule checks (PARAM A100, our current best, 1 Dec)

Jobs 815269 / 815270. Read with `eh_read.py`; rules fixed before the runs.

**A. Per-frame reset** (`NADIR_LCS_PER_FRAME`, required by the end-term rules) **vs the old cross-frame timing state:** adopted.

| Set | Difference [95 % CI] | Better / worse | New wrong | Frames ≥ 26 s |
|---|---|---|---|---|
| dev2 | +0.0000, identical on all 500 | 0 / 0 | 0 | 4 vs 4 |
| d1 | +0.0008 [+0.0000, +0.0024] | 1 / 0 | 0 | 1 vs 1 |

The d1 baseline ran on 27 Nov on the original d1 store; the reset run used the store rebuilt on 1 Dec. That 499 of 500 frames are identical also checks the rebuild. The one frame that differs may come from the rebuild rather than the reset.

**B. Yaw / pitch / roll given as −180..180 instead of 0..360:** passes. Every answered frame is identical (status, and position within 0.01 m) on dev2 and d1. The only 3 differing frames (2 dev2, 1 d1) were unanswered in both runs: `fallback_guess` at the 26–27 s deadline, 0 points either way. Only the unscored guess position moved.

**C. SRTM 30 m instead of GLO-30** (the organisers computed `alt_takeoff_pt_dem` with SRTM): **both rejected, GLO-30 stays.**

| Variant | dev2 + d1 pooled [95 % CI] | Better / worse | dev2 | d1 |
|---|---|---|---|---|
| C1: SRTM everywhere | **−0.0062 [−0.0112, −0.0016]** | 3 / 19 | −0.0100 | −0.0024 |
| C2: SRTM height, GLO-30 tilt | −0.0008 [−0.0031, +0.0006] | 2 / 4 | −0.0016 | +0.0000 |


### 2.6 Earlier reference numbers (PARAM A100, not paired with the above)

| Config | dev2 | d1 |
|---|---|---|
| `g20_tiltsel_hs_f150_s1500` (our previous current best) | 0.8914 | 0.9476 |
| `g20_tiltsel` (s250 everywhere) | 0.8798 | 0.9388 |

The numbers in 2.1–2.4 are lower in absolute terms. They come from a different preprocessed store per set (dev2 rebuilt from the raw tile; d1 rebuilt on 1 Dec) and from slower GPUs. **On the L4, 17–49 frames per set run past 26 s, against 1–4 on PARAM's A100**, so the absolute scores are held down by the time limit. **Only paired differences on one setup are comparable**, and any difference that comes from time (as with the abstention preset) depends on the hardware.

## 3. Caveats

- **d1 and dev2 are evaluation-only.** Nothing was tuned on them in this round. W's `last_answer_z 6.1` was chosen by MVP_Orin on runs that included them, so W's numbers are report-only.
- **No Orin NX timing yet** for this config. The L4, which is faster than the Orin, already sends 17–49 frames per set past 26 s (29 on d1 even without the abstention preset), so time is the main risk on the target.
- **Not run on PARAM.** All numbers come from Modal L4 and the laptop. Harness and readers: `current_best/engine/tools/modal/` (`w_modal.py`, `read_pair.py`, `read_pooled.py`, and the raw result text files).
