# verifyz: verify_z on the GPU

`verify_z` (`fine_bs/nadir/ir_engine.py`) runs on the NX's CPU: ~0.6-0.7 s per call, up to 8 calls per unanswered frame (3 threads, so ~1.8 s).
`nadirx/verify_v2.py` moves it to the GPU. Nothing is wired into the config; the lead integrates it.

```python
from nadirx.verify_v2 import verify_z_v2, verify_z_many
z  = verify_z_v2(q, gray, H, impl="fused", dev=None)            # same inputs / output as verify_z (float or NaN)
zs = verify_z_many(q, [gray_i...], [H_i...], impl="fused")      # the <= 8 candidates of one frame: 2 host syncs, 1 NCC launch for all
```
`q` uint8 (the 0.5-scale query), `gray` uint8 crop, `H` 3x3. `dev=None` = cuda if available else cpu. Default impl is `"cpu"` (current behaviour).
Caller change in `ir_engine.py` (lead): replace the `ex.map(... verify_z ...)` / list comprehension by one `verify_z_many(q05, [crops], [Hs], impl=cfg["verify_impl"])`.

## Versions (`VERSIONS` in verify_v2.py)
| impl | what | exact? |
|---|---|---|
| cpu | the original function (the vendored one if it imports, else a verbatim copy `verify_z_cpu`) | baseline |
| torch | GPU torch: OpenCV-exact warp (below), existing torch `cfog`, 5x5 erosion as max-pool (border = set, as cv2.erode), 25 shifted NCCs as batched two-pass reductions over stacked shifted crops (`chunk` shifts at a time, default 5; 25 = all at once, ~5x the temporary memory) | exact |
| fused | torch warp + `cfog_fused` (existing kernel) + the 25 shift x 9 channel masked NCC in one kernel `cuda_ops/v2_verifyz.cu` (grid 225 x ncand, 256 threads) | exact |

All paths use the same NaN rules (`len(ys) < 500`, `Ms.sum() < 200`, ring < 4, std <= 0) and float64 final z.

### CFOG equivalence (checked)
`cfog_rank.cfog` (cv2: Sobel ksize 3, per-direction `|gx cos + gy sin|`, GaussianBlur sigma 1 -> 9-tap kernel, REFLECT_101, circular 3-tap smoothing
along directions, divide by `sqrt(sum f^2) + 1e-6`) is the same algorithm as `coarse/rankers/cfog.py: cfog`; the max feature difference is 1.5e-7, so the
existing `cfog_fused` kernel is used, no new feature kernel. It is run on the bbox crop (borders reflect at the crop edge, as in the original).

### Warp parity with OpenCV
- `fixed5` (classic OpenCV): coordinates in double per 64x16 block, x32, cvRound, 5-bit fractions, 4 integer weights `round(w*32768)` (sum always 32768), `(sum + 2^14) >> 15`, zero border. Bit-exact against `cv2.remap` fed the same fixed-point maps (test).
- `float` (what cv2 4.13 on this laptop does, found by probing): float32 coordinates with fused multiply-add, `sx = fma(M0,x,fma(M1,y,M2)) * (1/W)`, float lerps, **ties round up**. 1 differing pixel (+-1 level) in 14.4 M on 30 random warps.
- Which one is used is detected once per process by probing cv2 (`_detect_mode`), so an older OpenCV on the board gets `fixed5`. The NX's OpenCV version is not known: unverified there.
- Mask warp (INTER_NEAREST): exact (0 differing pixels in all tests).
- Why this matters: CFOG normalises by gradient norm, so a +-1 grey level in a flat area changes a feature from ~0 to O(1). One differing pixel moved z by 5e-3 at z=21 before the tie-rounding fix. Parity of the warp is therefore the accuracy limit, not the NCC arithmetic.

### Precision of the NCC
Original: float32 numpy (pairwise sums), vs float64 same features: |ds| up to 3e-8 per shift. torch version: two-pass centred float32 sums, 4e-9 vs float64. Kernel: two-pass centred, per-thread Neumaier-compensated float32 sums, 256-leaf float32 tree: matches a float64 reference to < 2e-6 (test; observed values in the test output). z = (s0 - mean) / std with ring std often ~0.02, so errors are amplified ~50x; observed |dz| below.

## Results on this laptop (CPU torch, CPU build of the kernel)
See the "Test results" section at the bottom (filled from `python tests/check_verifyz_v2.py`).

## Cost estimate per call on the NX (4 SMs, 612 MHz, ~100 GB/s) - not measured
Sizes: crop 640x480 (307 k px), footprint bbox + 80 px margin ~ 300x350 = 105 k px.
- warp (torch, 2 warps over the crop, ~40 small elementwise kernels, float64 coordinate step ~ 0.6 MFLOP fp64 -> negligible): ~20 MB traffic, launch bound ~1-2 ms.
- CFOG x2 (fused kernel): read 0.4 MB, write 2 x 3.8 MB each: < 1 ms each (compute ~0.2 GFLOP: ~1 ms).
- NCC kernel (fused): 225 blocks x 2 passes x 105 k px x 9 B = 0.43 GB of L2 traffic (the 2 planes of one channel are 0.84 MB, shared by the 25 shift-blocks that run together, so DRAM sees ~8 MB); ~225 x 105 k x ~40 flop = 0.95 GFLOP (compensated adds) -> 2-4 ms ideal at 0.63 TFLOPS, 10-20 ms realistic (divergent mask branch, L2 ~150 GB/s).
- torch NCC: per chunk of 5 shifts ~ 12 passes over a (5,9,105 k) float tensor (19 MB) = 230 MB, x5 chunks ~ 1.1 GB -> 10-15 ms bandwidth bound, ~40-80 ms with launches.
- Expected per call: fused ~15-30 ms, torch ~50-100 ms, vs 600-700 ms on the CPU: 8 candidates ~0.15-0.25 s (fused, batched) vs ~1.8 s with 3 CPU threads, and the 3 CPU cores are freed. Two syncs per frame.
- Peak GPU memory: torch chunk 5: ~5 x 19 MB temporaries + crops < 150 MB; fused: packed features 8 x 2 x 3.8 MB = 60 MB.

## Benchmark
`python -m bench.v2_verifyz --json verifyz.json` on the board (real shapes, 20 reps, CUDA events); `--tiny` for a CPU path check. Rows: single call and 8 candidates, per version, ms, peak GPU MB, max |dz| vs cpu, same answer.

## Tests
`python tests/check_verifyz_v2.py [--quick]` (CPU only, prints `verifyz_v2 ok`): table + warp parity, AddressSanitizer run of the kernel at awkward sizes (1x1 crops, shifts larger than the crop), kernel vs float64, z of torch and fused vs the original on >= 30 placements incl. NaN cases, batched = single.

## Unverified / could not run here
- No CUDA run at all: NVRTC compile of `v2_verifyz.cu`, speed, the estimates above, float64 elementwise use on the GPU (slow on Orin, tiny here).
- The OpenCV version on the board (decides fixed5 vs float warp; both implemented, auto-detected). Other OpenCV builds may round differently in rare pixels.
- `fused` cfog on CPU uses the shim of the existing kernel; on GPU the existing kernel itself.
- Real thermal/satellite data: tests use synthetic textured crops; z is sensitive to 1-grey-level differences in flat regions, so a real-data A/B of accept decisions is advisable (expected identical).

## Test results (laptop, CPU; `python tests/check_verifyz_v2.py`, cv2 4.13)
- Warp: table and fixed5 warp bit-exact vs cv2.remap (720 k px); detected arithmetic "float"; vs cv2.warpPerspective 0 differing px of 622 k non-zero (12 warps); nearest mask 0 differing.
- Kernel vs float64: max |d| 5e-8, counts exact; AddressSanitizer run clean (1x1 crops, shifts larger than the crop).
- z, 46 placements (43 finite, 3 NaN): torch max |dz| = 1.5e-5 (46 cases), fused (CPU build of the kernel, 12 cases) max |dz| = 1.6e-6; z range -2.2 .. 107; NaN mismatches: 0. `verify_z_many` equals single calls. Original cpu: ~39 ms/call on the M3 (the board is ~16x slower per the context note).
- The vendored ir_engine did not import in this environment, so the baseline is the verbatim copy `verify_z_cpu`; the test checks equality with the vendored one when it imports.
