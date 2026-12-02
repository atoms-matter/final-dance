# cfogncc: tiled (overlap-save) masked NCC for CFOG / structural

Code: `coarse/rankers/cfog_ncc_v2.py` (`masked_ncc_v2`, `plan`, `best_tile`, `VERSIONS`), kernels `cuda_ops/v2_cfogncc.cu`
(launcher `cuda_ops/v2_cfogncc.py`, CPU shim `cuda_ops/v2_cfogncc_shim.cpp`), test `tests/check_cfogncc_v2.py`, bench `bench/v2_cfogncc.py`.
Nothing existing is edited: integration (calling `masked_ncc_v2` from `Cfog.one`) is for later.

## Problem
Per scale, `Cfog.one` does about 31 full-crop FFTs (C = 9: 9 map rfft2 + sq + mask + 9 query rfft2 padded to the crop + numerator irfft + variance irfft
+ 9 local-sum irfft2), keeps ~1 GB of map spectra, and the query (60-400 px) is zero-padded to 5184 x 5184 for nine transforms.

## Interface
`masked_ncc_v2(fm, sq, q, mask, n_out_h=None, n_out_w=None, impl="full", allow=None, **opts)`

- `fm` (C, H, W) map features (not the FFT), `sq` (H, W) = sum_c fm_c^2 (from `cfog_fused(..., with_sq=True)`; `None` computes it, needed for structural),
  `q` (C, h, w), `mask` (h, w). Returns (n_out_h, n_out_w), default (H - h + 1, W - w + 1); output (i, j) = NCC with the query's top-left at map pixel (i, j).
- `allow` (bool, output shape): tiled versions skip tiles with no allowed output; **those outputs are -inf (not NCC)**; allowed outputs are always
  computed. `full` ignores `allow`. Tiles whose features are all zero (off the map) are not transformed; their outputs are 0.0.
- opts: `T` (power of 2, default smallest of 512/1024/2048 >= 2 max(h, w); `"best"` = least estimated bytes, `best_tile`), `tiles_per_batch` (default from
  `max_mb`=384), `use_kernels`, `skip_zero`, `fill`, `stats` (dict: tile counts, kept, zero, skipped, est. peak bytes, kernels used, fp16 fallbacks, graph used),
  `check_overflow` (mixed), `fused` (full: use `masked_ncc_fused`).
- `VERSIONS`: name -> ("exact"|"changes", description).

## Versions
| impl | status | what |
|---|---|---|
| `full` | baseline | `map_fft` + `masked_ncc` (or `masked_ncc_fused`, `fused=True`) |
| `tiled` | EXACT (float rounding) | Overlap-save. Tile T x T, hop (T-h+1, T-w+1) so every tile's valid outputs need no wrap. Query: C rfft2 + mask rfft2 at T once. Per batch of tiles: `v2n_gather` (zero-padded copy of C channels + sq) -> ONE batched rfft2 of (nb, C+1, T, T) -> `v2n_prod` (one pass: numerator sum_c Fm_c conj(Fq_c), Fsq conj(Fk), Fm_c conj(Fk) for every c, into one (C+2) plane buffer) -> ONE batched irfft2 -> `v2n_finish` (var = S(sq) - sum_c S(m_c)^2/n channel by channel as the original, clamp 1e-6, divide, write only the B x B valid outputs). Kernels when `v2_cfogncc.ops(dev)` builds, otherwise the pure-torch implementation of the same math (CPU fallback and test oracle). |
| `tiled_mixed` | CHANGES results | Numerator path in fp16: map tiles (mean removed per channel, which leaves the numerator unchanged because the query sums to zero under the mask, and scaled by a power of 2 so |F| <= 2^14), query spectra, `v2n_prod_h` (fp32 accumulation, fp16 store, times 2^-16), fp16 inverse with `norm="forward"` (no 1/T^2 inside the half transform), rescaled in `v2n_finish`. Variance path stays fp32 (the existing comment: fp16 variance fails). A batch whose fp16 numerator is not finite is redone in fp32. |
| `tiled_graph` | EXACT | `tiled` with the per-batch sequence captured once in a CUDA graph (static origin tensor, last batch padded by repeating its last tile, whose duplicate writes are identical), replayed per batch. GPU only; any failure falls back to eager `tiled` (`stats["graph_error"]`). Per call the graph is captured on that call's tensors, so it pays only with many batches. |

Switch on: `masked_ncc_v2(..., impl="tiled", allow=allow)` in place of `map_fft` + `masked_ncc`; no config touched.

## Measured on the CPU (tests/check_cfogncc_v2.py, all pass)
Kernels run through the CPU shim (and again with an ASan/UBSan build at awkward sizes). Planted-query cases n = 300..700, h, w = 23..120, odd sizes,
query at the top-left and bottom-right corners, T from 128 to 512, structural (8 channels, sq computed), `allow` circle:
- tiled vs `masked_ncc`: max abs diff 7e-7 .. 3.6e-6 (limit 1e-5); `masked_ncc` itself is 1.4e-6 .. 2.9e-6 from a float64 oracle, tiled 1.2e-6 .. 2.7e-6. Top-20 peaks
  (`CF.peaks`, NMS 5) identical in position and order in every case; the best peak is the planted place. Kernels vs the pure-torch tiled math: 1.8e-6.
- `allow` circle: 3/25 tiles skipped at n = 400 (about 21 % at real sizes by `plan`); diff inside the circle 1.7e-6; z-score identical (7.0182).
- All-zero region: the original `masked_ncc` returns FFT rounding noise (up to 1e-3 at n = 420, amplified by the 1e-6 variance clamp) where the float64
  oracle is 0; tiled is no farther from the oracle (6e-4). So a 1e-5 match to `masked_ncc` is only possible away from zero regions; whole zero tiles give 0.
- `tiled_mixed` (fp16 emulated: inputs, spectra, accumulated spectrum and numerator result rounded to fp16): max abs deviation 3.0e-4 .. 3.5e-4, mean 1.6e-5 .. 4e-5;
  best peak unchanged in all cases; top-20 positions shared 20/20, 19/20, 19/20 (order differs in two; near-ties in the NMS). Needs the real-data A/B.

## Arithmetic at real sizes (`plan(n, h, w)`, estimates)
Model: real FFT = 2.5 N log2 N flops; a cuFFT moves 16 N bytes on a plane too big for L2 (2 passes) and 8 N if the plane fits the 4 MB L2 / 4 (T <= 512);
element-wise kernels read and write once; circle = disc inscribed in the output grid. Tile FFT count per kept tile: (C+1) forward + (C+2) inverse = 21.

| scale | n | query | T (rule / best) | tiles kept/all | full FFTs, size | full GFLOP | full GB | tiled GFLOP (rule) | tiled GB (rule) | tiled GB (best T) | full peak MB | tiled peak MB/tile |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 m | 5184 | 60 | 512 / 512 | 121/144 | 31, 5184² | 54 | 20.4 | 33 | 13.3 | 13.3 | 2461 | 42 |
| 2 m | 5184 | 128 | 512 / 512 | 161/196 | 31, 5184² | 54 | 20.4 | 44 | 17.7 | 17.7 | 2461 | 42 |
| 2 m | 5184 | 250 | 512 / 2048 | 311/361 | 31, 5184² | 54 | 20.4 | 84 | 34.1 | 22.8 | 2461 | 42 |
| 2 m | 5184 | 400 | 1024 / 2048 | 58/64 | 31, 5184² | 54 | 20.4 | 70 | 35.8 | 22.8 | 2461 | 168 |
| 4 m | 2592 | 64 | 512 / 512 | 33/36 | 31, 2592² | 13 | 5.1 | 9 | 3.7 | 3.7 | 615 | 42 |
| 4 m | 2592 | 128 | 512 / 512 | 44/49 | 31, 2592² | 13 | 5.1 | 12 | 4.9 | 4.9 | 615 | 42 |
| 4 m | 2592 | 200 | 512 / 1024 | 58/64 | 31, 2592² | 13 | 5.1 | 16 | 6.4 | 5.7 | 615 | 42 |
| 8 m | 1296 | 64 | 512 / 512 | 9/9 | 31, 1296² | 3 | 1.3 | 3 | 1.0 | 1.0 | 154 | 42 |
| 8 m | 1296 | 128 | 512 / 512 | 11/16 | 31, 1296² | 3 | 1.3 | 3 | 1.2 | 1.2 | 154 | 42 |
| 16 m | 648 | 64 | 512 / 256 | 4/4 | 31, 648² | 1 | 0.3 | 1 | 0.5 | 0.3 | 39 | 42 |
| 32 m | 324 | 64 | 512 / 256 | 1/1 | 31, 324² | 0 | 0.1 | 0 | 0.1 | 0.1 | 10 | 42 |

Reading: **the gain is modest, not a 2-3x**. Tiling removes the 9 query FFTs at crop size and the 1 GB of resident spectra (peak memory ~2.4 GB -> 40-170 MB per
tile, times `tiles_per_batch`), and the circle drops ~12-25 % of tiles, but the overlap re-transforms the valid-region margin: the cost ratio is
(T/B)^2 x kept fraction. At the rule's T = 2 max(h, w) the inflation is up to 1.8x, so bytes are 0.65-0.9x of `full` for queries up to ~130 px at 2 m and
*worse* for 250+ px (use `T="best"`; 1.1x at T = 2048). The 8 m and coarser rows are tiny (< 1.5 GB total, one or a few tiles): no gain expected; keep `full`
there. Launches per kept batch: 6 (gather, rfft2, prod, irfft2, finish, + allocation) instead of ~60 element-wise + FFT calls, which matters on the 4-core A78AE;
`tiled_graph` cuts that further but is unmeasured. Bandwidth-bound estimate at 102 GB/s: full ~200 ms, tiled (2 m, 128 px) ~175 ms; the real gain must come
from the measurement (cuFFT batching efficiency at T = 512, L2 residency of one tile's planes), which this machine cannot provide.
`tiled_mixed` as specified does NOT reduce work in this form: the variance path needs fp32 spectra of all C channels anyway (local masked sums), so the half
numerator path is an *extra* half forward FFT of C channels, a half product and one half inverse (plan: ~24.9 GB / 56 GFLOP vs 20.5 GB / 40 GFLOP for tiled at 2 m, 128 px).
It could pay only on hardware where fp16 FFT is much faster than the extra memory traffic costs, or if the variance were obtained another way; treat it as an accuracy probe.

## Benchmark (GPU, later)
`python bench/v2_cfogncc.py --json cfogncc.json [--reps 20] [--cases 5184x128,2592x128]`: versions full, full_fused, tiled, tiled_best, tiled_mixed, tiled_graph at
(n, query) = 5184x{60,128,250,400}, 2592x{64,128}, 1296x64, 648x64; ms median (CUDA events), peak MB, max diff vs full inside the circle, same top-20, best peak at planted place.
`--tiny` runs the CPU code path (pure torch / fp16 emulation, or kernels if a shim is loaded).

## Unverified (no GPU here)
CUDA/NVRTC compilation of `v2_cfogncc.cu` (asm `cvt.f32.f16` / `cvt.rn.f16.f32` as in geoloc_kernels.cu); native half-precision cuFFT (`rfft2` of float16 -> complex32, power-of-2 sizes
only; `view_as_real`/`view_as_complex` on complex32; unnormalised half inverse); the fp16 scale constants (2^14 spectrum bound, g = 2^-16) were chosen by bounds, not measured on
real maps, and overflow is only guarded by the finite check; CUDA graph capture with cuFFT plans and the ctypes launches on the capture stream; all timings and the byte/FLOP model; behaviour
of `torch.fft` on non-contiguous outputs (every kernel input is `.contiguous()`). float16 of the real features' dynamic range (structural channels are std-normalised, not bounded by 1).
