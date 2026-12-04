# speed_v2 / tokcorr: token-search correlation and robust re-rank

Files: `coarse/rankers/tokcorr_v2.py` (Part A `MapFFTv2`, `plan`, Part B `rerank_robust_v2`), `cuda_ops/v2_tokcorr.cu` + `v2_tokcorr.py` +
`v2_tokcorr_shim.cpp` (re-rank kernel, launcher, CPU test build), `tests/check_tokcorr_v2.py`, `bench/v2_tokcorr.py`. No existing file is edited;
every version is off until a caller asks for it by name. Nothing here was run on a GPU.

## Part A: MapFFTv2(M, impl=..., cache=True, group=8, allow_tiles=None, scale="pt")

Same `many(Ks)` contract and outputs as `dino_tokens.MapFFT` (it subclasses it). The baseline is `impl="bmm"` (without skipping it calls the original `many`).

| impl | exact? | what it does | cached bytes vs baseline |
|---|---|---|---|
| `bmm` | exact | current code: complex64 spectra, complex `torch.bmm` per frequency | 1x |
| `planar` | exact | planes `[mr; mi]` fp32 (P, 2C, tiles); photo side `[kr -ki; ki kr]`; ONE real bmm (the 4M product), TF32 forced off by a scoped switch | 1x |
| `planar3m` | exact (cancellation: im = p3 - p1 - p2, about 1e-6 of the largest term) | Karatsuba 3M: p1=kr.mr, p2=ki.mi, p3=(kr+ki)(mr+mi); 3 real bmm | 1.5x (third plane) |
| `planar_tf32` | CHANGES | `planar` with TF32 tensor cores (10-bit mantissa inputs, fp32 accumulate), ~1e-3 relative | 1x |
| `half` | CHANGES | planes stored fp16; fp16 tensor-core bmm, fp32 accumulate and fp32 output; per-(frequency, tile) scale on the map side, per-(frequency, version) scale on the photo side, undone in fp32 after the GEMM (prevents fp16 overflow at DC: a tile's DC sums up to ~1e4-1e5 values) | 0.5x |
| `half_bf16` | CHANGES | bf16 planes, no scaling needed (fp32 range), 8-bit mantissa | 0.5x |

Notes
- 3M is not a win when memory-bound: it saves 25 % of the multiplies but reads 50 % more bytes (the third plane `mr+mi` has to be cached; computing it on the fly needs
  an extra pass). It is there for completeness / for a compute-bound card. 4M in one real GEMM reads exactly the bytes of the complex bmm: planar's benefit is
  real-GEMM kernels (cuBLAS complex bmm kernels are less tuned) and a base for the half versions, not fewer bytes. Unverified until timed.
- `half` output: `torch.bmm(a, b, out_dtype=torch.float32)` (torch >= 2.8, CUDA) gives fp32 output from fp16 inputs; if the op is missing it falls back to an fp16 output then
  `.float()` (one extra rounding of each sum, relative 2^-11, `out32_ok` flag). On CPU the code rounds inputs to fp16 and does the GEMM in fp32 (what a tensor core accumulates);
  `emulate_fp16_out=True` emulates the fallback. `scale="pt"` needs two FFT passes while building the cache (cache build 2x), `scale="l1"` one pass with a looser bound
  (a bit more error; tested). `half` with `cache=False` is only allowed with `scale="l1"`.
- `group` is the number of versions per pass over the cached spectra: flop per cached byte = V (bmm fp32/planar), 2V (fp16). The Orin NX balance point is ~6 flop/B (fp32) and
  ~49 flop/B (fp16 tensor), so fp16 stays memory-bound up to V ~ 24; `group=16` halves the passes of the 86-version search again. Cost: the fp32 accumulator (P, 2V, tiles)
  grows with V (540 MB at V=8 and 64 tiles, 1.1 GB at V=16, 2.2 GB at V=32).
- Tile skipping (`allow_tiles`): bool mask(s) over score-map positions (or a callable `(ny, nx, B) -> (ny, nx)` bool). Map tiles whose valid outputs are all
  disallowed are not transformed, stored or multiplied (cache, bmm and irfft all shrink by the kept fraction). EXACT on allowed outputs; outputs in skipped tiles are 0 (and
  the valid-count map is 0 there too, so `correlate_many` turns them into nan, which `peaks` ignores). The mask is fixed per cache: it must cover every version later
  passed to `many`. Helpers: `circle_allow(H, W, n, radius_tok, centre)`, `tile_mask_from_allow`, `geometry`.
  Saving at realistic geometry (T=256, kernel 47, 5 km circle centred in the crop, from `tests/check_tokcorr_v2.py`):
  token 7.0 m: crop R=5.2 km 12 %, 6 km 26 %, 7 km 54 %; token 10.9 m: 31 / 17 / 51 %; token 17.1 m: 19 / 6 / 40 %. The tiles are big (up to 1.4 km), so it is
  lumpy: 6-54 %, typically ~20 %. Smaller tiles (T=128) skip more but only work for kernels up to ~50 padding, which n=47 just misses; not tried.

Accuracy emulated on the CPU (tests, C=16, 70x85, T=32, structured data with a planted photo; deviation relative to the largest score):
exact versions <= 1e-7 (top-200 peaks identical); `half` 7.8e-5 (top-200 overlap 99.7 %, |dz| 1e-4); `half` l1 scale 7.9e-5; fp16-output fallback 1.05e-4; `half_bf16`
5.9e-4 (overlap 99.0 %, |dz| 0.005). This says nothing about real tokens (PCA-ed DINO, 128 channels, much larger tiles with more dynamic range): the A/B on real data decides.
TF32 cannot be emulated on the CPU (the test shows no deviation for it); expect ~1e-3.

`plan(H, W, n, versions, group, impl, active=1.0)` gives bytes and FLOPs; `plan_table()` the grid. A few rows (T=256, one `many()` over C=128 tokens crop; bytes include the cache read,
photo spectra, accumulator and irfft output; roofline floors are NOT predictions: bandwidth 102.4 GB/s, fp32 0.63 TFLOPS, fp16 tensor 5 TFLOPS):

| impl | crop, n | versions/group | cache GB | passes | total GB moved | GFLOP/pass | floor ms (bw / flop) |
|---|---|---|---|---|---|---|---|
| bmm | 1430, 47 | 19/8 | 2.16 | 3 | 9.3 | 21 | 91 / 102 |
| bmm | 1430, 47 | 86/8 | 2.16 | 11 | 34.2 | 21 | 334 / 373 |
| bmm | 1430, 47 | 86/16 | 2.16 | 6 | 24.3 | 43 | 238 / 406 |
| half | 1430, 47 | 19/8 | 1.08 | 3 | 6.1 | 21 | 59 / 30 |
| half | 1430, 47 | 86/8 | 1.08 | 11 | 22.3 | 21 | 218 / 108 |
| half | 1430, 47 | 86/16 | 1.08 | 6 | 17.8 | 43 | 174 / 118 |
| planar3m | 1430, 47 | 86/8 | 3.25 | 11 | 46.1 | 17 | 450 / 297 |
| bmm | 430, 47 | 19/8 | 0.30 | 3 | 2.7 | 5 | 26 / 25 |

Reading: at the large crop the cache read is only about a third to a half of the bytes (photo spectra, accumulator, irfft I/O make up the rest), so `half` cuts total bytes by
~1.5x, not 2x, and fp32 work (FFTs, 4 SMs) then limits; `group=16` + `half` gives ~1.9x fewer bytes than bmm/8 for 86 versions. Expect gains of 1.3-2x at best on the
correlation part, plus tile skipping (up to ~20 % typical). Large-V accumulator memory has to fit next to the 1 GB cache on a 16 GB shared board.

## Part B: rerank_robust_v2(P, m, M, ys, xs, pad, q=0.5, impl="torch" | "fused")

- `torch` (exact): `windows_at` + `rerank_robust` in chunks of 25 spots (as `Locator._robust`).
- `fused` (exact; fp16 map variant changes results through the map's rounding): `rerank_robust_kernel` / `_f16`. One block (256 threads) per candidate spot; threads own
  photo cells, each computes the C-channel dot product straight from the map crop (0 outside the crop, as `windows_at`), keeps it in shared memory as an order-preserving
  32-bit key (invalid cells = key 0), then a 32-step bitwise search (block reductions, no atomics / shuffles) finds the k-th largest key, k = max(1, int(q * nvalid)); the mean is
  (sum of values above it + (k - count above) x the k-th value) / k, so ties give the mean `torch.topk` gives. No (200, 128, n, n) tensor (226 MB at n=47) is built; the map
  window is read once per spot (128 x 2209 x 4 B = 1.1 MB per spot, 226 MB per 200 spots from L2/DRAM, with nothing written back: the torch path writes the window tensor and reads it
  again, so ~3x fewer bytes). Shared memory ~11 KB per block; limit n*n <= 2304 (n <= 48; `-DNMAXC` to raise). nvalid = 0 returns 0 (torch raises). `q` arrives as fp32; k uses
  `(double)q * nvalid`, identical to Python for q = 0.5 / 0.25 / 1.0 but could differ for q like 0.3 at exact-integer products (tested ties and q = 0.3 for agreement on the random data).
- Result vs torch: worst difference relative to max(|score|, 0.1 max|score|) 7.5e-7 over random data (n = 1, 5, 9, 13, 47, spots over the whole score map incl. corners, nvalid odd,
  q 0.5 / 0.25 / 1.0, integer data with ties, fp16 map vs torch on the same rounded map).
- Note: a prior one-gather re-rank was 2.8x slower at 4 SMs (CONTEXT.md). This kernel is different (no gather, no big intermediate), but whether it wins on 4 SMs is the open
  question: 200 blocks over 4 SMs, each ~280k MACs + a ~32-iteration select with ~12 block barriers each; the benchmark decides.

## How to switch on / benchmark

```python
from coarse.rankers.tokcorr_v2 import MapFFTv2, rerank_robust_v2, circle_allow
fft = MapFFTv2(Mc, impl="half", group=16, allow_tiles=[circle_allow(H, W, n, radius_tok)])  # in place of MapFFT(Mc, ...); fft_valid likewise
rs = rerank_robust_v2(Pc, mk, Mc, iy, ix, n - 1, cfg["robust_q"], impl="fused")           # in place of the 25-chunk windows_at loop
```
`python tests/check_tokcorr_v2.py` (CPU, ~1 min). `python bench/v2_tokcorr.py --json out.json` on a GPU (real shapes: C=128, 1430x1430 crop, 19 and 86 versions, group 8 / 16, with and
without skipping; re-rank K=200, n=47, fp32 and fp16 map); `--tiny` on a CPU. For the lead's integration: apply the same `impl` / `allow_tiles` to `fft_valid` (the validity count map), skipping is per MapFFTv2 instance.

## Unverified (no GPU here)
NVRTC compile of `v2_tokcorr.cu` (checked only as C++ through the CPU shim and ASan/UBSan clean at n = 1, 2, 7, 9, 47, tiny crops, block 32-256); speed of every version; cuBLAS behaviour of the
strided-batch real bmm at 33024 tiny batches (M = 16 rows); `bmm(out_dtype=float32)` on the board's torch; TF32 and fp16 tensor-core rounding (emulated only for fp16 storage); the peak GPU memory
of the accumulator at group 16-32; accuracy on real DINO tokens.
