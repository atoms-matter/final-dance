# cfoglean: lean CFOG ranker with a section timer

Code: `coarse/rankers/cfog_lean_v2.py` (`CfogLean`), kernels `cuda_ops/v2_cfoglean.cu` + `v2_cfoglean.py` + `v2_cfoglean_shim.cpp` (3 small multi-channel
element-wise kernels, NEW files beyond the brief), test `tests/check_cfoglean_v2.py`, bench `bench/v2_cfoglean.py`. Nothing existing is edited.

## Why
Measured CFOG time (Nano 5.4 s; Orin emulation 2.5 s) is 4-5x the FFT bandwidth model (P1 section 1.1: ~79 GB per photo, ~1 s on the NX). The rest is outside the FFTs.
Candidates visible in `Cfog.one/locate` (all removed or measured by `CfogLean`):
- the 2 m crop is read, copied to the GPU and its features computed separately for cfog_fine and struct (the crop and canvas are identical), canvas + erosion done twice;
- `torch.cuda.empty_cache()` after every check (note: `Cfog.locate` tests `self.dev == "cuda"`; `nadirx/coarse.py` passes the string "cuda", so it does run on the board), forcing cudaMalloc/cuFFT workspace churn;
- `allow` = two 2-D coordinate arrays + hypot (3 x 100 MB passes) built three times; `peaks` = nan_to_num, where, 2 x runmax (8 passes each axis), ==, where, topk over 25 M cells;
  z = two boolean-index compactions (`ncc[allow]` twice) plus ~5 host syncs; FFT sizes from `getOptimalDFTSize` (5625 = 3^2 5^4 etc. can be slow in cuFFT).

## Use
`CfogLean(dev, fused=True, impl="lean_num", profile=False, **opts).locate(f, scene, folder, px, py, err_cfg, dyaw, dscale)` -> same dict as `Cfog.locate`.
`.timings` (seconds, summed over the three checks): load_frame, north, canvas, crop_read, features, rank_proj, map_fft, ncc, allow, peaks, z, empty_cache, `_first_call`,
`_peak_alloc_mb` (profile only); `.info` per check: gsd, crop n, FFT size, channels, query size. With `profile=True` the device is synchronised around each section (device-accurate,
slower overall); without it the numbers are host wall time and add no syncs (an enqueue-only section looks cheap there and its cost appears at the next sync: use the profile pass to attribute).
`PRIOR_M` / `HIT_M` are read from `coarse.rankers.cfog` at call time. Opts: rank, num, stride, chunk (4), pow2_fft (None | "23" | "pow2"), empty_cache, share, fast_post.

**Opt-in `ncc` option** (`v2_cfog_opts: {"ncc": "full" | "tiled" | "auto"}`, default `"full"` = nothing changes): routes the masked NCC through `cfog_ncc_v2.masked_ncc_v2(impl="tiled")` (exact; max |dNCC| vs the full FFT path ~1e-5 at rounding level on the CPU checks; with the rank projection the result is rescaled so the denominator keeps the unprojected query energy). `"auto"` = tiled only when the map crop side `n >= 4096` and the template side `max(h, w) <= 160`, else full. Ignored with `stride`. Orin NX, 15 W (`bench/v2_cfogncc.py`): 5184 x 5184 map, 60 x 60 or 128 x 128 template 2.39 s full vs 1.03-1.22 s tiled (same answers); 250 / 400 templates tiled about equal or slower; maps <= 2592 tiled slower. Arm file: `tools/param/arms/ar7n_tiledncc.json` (ar7_nodesc + `ncc: auto`). Not yet measured end to end on the board.

## Versions
| impl | status | content |
|---|---|---|
| `orig` | baseline | `Cfog.locate` line for line with timers (the test asserts equality with the real one) |
| `lean` | EXACT | shared crop/canvas/mask/allow per scale; no empty_cache; `allow` from 1-D float32 vectors (same values as the meshgrid version); z from float64 masked sums; peaks by block maxima (`max_pool2d` with indices) + 8-neighbour test (+ exact window scan only for undecided blocks); ONE device-to-host sync. NCC bit-identical to orig; spots identical; z within 2.4e-7. Differences: cells with exactly equal values inside one NMS block: only the first is a candidate (orig keeps all); ties ordered by flat index; NaN in ncc not mapped to -1e9. |
| `lean_rank` | EXACT to rounding | P1 lever 1: 9 CFOG channels -> 7 (orthonormal DFT basis without k = 3), 8 structural -> 6 (basis E = QR(D B^T): B the 6 harmonics k = 0, 1, 2, 4, D = 1/(sigma_b + 1e-6) of the map crop, projection done straight from the raw channels so the standardised ones are never written). FFTs 31 -> 25, 27 -> 21. |
| `lean_num` | EXACT to rounding | P1 lever 4: query + mask spectra by `fft(rfft(x, n=s, dim=-1), n=s, dim=-2)` (the zero rows skipped in the first pass); channel groups (`chunk`) summed in one kernel pass (`v2l_cmul_sum`), local-sum products in one pass (`v2l_prod_w`), square-accumulate in channel order (`v2l_sqsub`). Torch fallback if the kernels are unavailable. |
| `lean_stride` | CHANGES | P1 lever 2: variance terms on a stride-s grid (default 4, option stride=2) by spectral folding (`_fold`, Hermitian mirror for the half spectrum), bilinear interpolation; CFOG interpolates the whole variance, structural keeps S(sq) exact and interpolates only the channel-sum term. FFT size forced to a multiple of 2 s (smallest 5-smooth). |
`pow2_fft`: "23" = smallest 2^a 3^b >= n, "pow2"; exact to rounding.

## Test results (CPU, kernels through the shims and again with torch only; PRIOR_M 50 m, HIT_M 10 m, UTM-sized origin, maps written as real pan_<gsd>.npy/.json)
- orig == `Cfog.locate` (lists, z); every check has 11-13 peaks.
- lean: NCC maps bit-identical (0.0), lists identical (float32 coordinates equal), |dz| <= 2.4e-7. `_post` vs `peaks` + boolean z on random fields (nms 3..12): 20/20 peaks identical, z equal to 1e-6.
- lean_rank / lean_num: NCC within 1e-5 (the limit is 5x orig's own error against a float64 oracle: 2 m CFOG 1.7e-6, structural 3.7e-7 (orig 1.2e-6, 5e-7), 4 m CFOG (a 26 x 26 output, low-variance windows) 8.6e-6 vs orig's 3.5e-6 from the oracle); lists identical, |dz| 5e-6 (kernels) 1.2e-5 (torch).
  Basis claims: singular values of the channel matrix: CFOG 7th 1.8e-3, 8th/9th 1.7e-8 (rank 7); structural 6th 5.7e-2, 7th/8th 4e-8 (rank 6). The analytic structural basis leaves a residual of 5e-8 on the standardised map channels.
  **Structural query**: standardised with its OWN per-channel std it lies outside the map's 6-dim span (residual 8.7e-2), so it is projected with the map's E and qsum is taken from the unprojected query (done; projecting it and using the projected qsum would be wrong).
- pow2_fft "23" / "pow2": NCC within 1.1e-5, lists equal.
- lean_stride (tiny queries of 28-42 px, so only a trend): stride 4, 2 m CFOG max |dNCC| 1.3e-2 / mean 8.5e-4 / top-20 shared 18/20 / top-200 overlap 0.94; structural 1.1e-2 / 4.5e-4 / 20/20 / 1.00; 4 m CFOG (26 x 26 outputs) 1.2e-1, 7/20, 0.64. Stride 2: 5.6e-3 / 2.1e-4 / 18/20 / 0.94; structural 2.3e-3 / 20/20 / 1.00; 4 m CFOG 6.8e-2, 9/20, 0.82.
  Errors scale with (s / query)^2; P1 reports 3e-3 and top-200 0.99 for a 96 px mask, so the real-size A/B is needed. The folding itself is exact (stride-sampled result reproduced to 1e-5).
- ASan/UBSan run of the three kernels clean at awkward sizes. The CPU shim is slow (thread per kernel thread; a locate takes ~5 s here) and was seen to stall once or twice when the script was started in the background; run it in the foreground.

## Bench (GPU, later)
`python bench/v2_cfoglean.py --json cfoglean.json [--reps 5] [--impls orig,lean,...] [--pow2]`: writes pan_2.npy (6000 x 6000) and pan_4.npy (3000 x 3000) synthetic copies, photos at 100 / 200 / 300 m
(320 x 256, f = 800 px, so 2 m crops of ~5100-5400 px), real PRIOR_M. Per impl and altitude: median warm locate() ms, first-call ms (plan creation, NVRTC), per-section ms from a profile pass,
unsynchronised per-section ms, peak allocated MB, FFT sizes, channel counts, lists equal to orig, max |dz|. Compare `--pow2` and `lean` vs `lean_rank` etc. to see which lever pays. `--tiny` runs the code path on a CPU (torch fallback if no shim).

## Unverified (no GPU)
All timings and the claim that the missing 4-5x is outside the FFTs (this is what the section timer is for); NVRTC compilation of `v2_cfoglean.cu`; cuFFT behaviour at the new sizes (5-smooth multiples of 8); that block-maxima peaks and the float64 sums are
cheaper than runmax on 4 SMs (the neighbour test runs on the host over ~6 k blocks at 2 m: negligible, but one transfer + sync remains); memory with `chunk` = 4 (4 x 117 MB of query spectra + 4 of products); the stride accuracy at real mask sizes;
the rank projection as a `torch.mm` (7 x 9 @ 9 x N) costs one read of the 9 planes and one write of 7 (P1 suggests folding it into `cfog_kernel`'s epilogue instead).
