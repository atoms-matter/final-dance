# speed_v2: faster versions of every pipeline stage, ready to benchmark

Status (16-17 Nov 2026; all 9 packages' benchmarks run on a CPU with `--tiny`): written and checked on a CPU only. **Nothing here has run on an NVIDIA GPU**: no NVRTC compile of the new kernels, no
timing, no real-data accuracy. Every switch defaults to the shipped behaviour, so this branch answers exactly as `main` until a `v2_*` key is set.

## Where the time goes (why these packages)
| Stage | Orin emulation, 1000 d1 frames (A100, MPS 5 %, 4 cores) | Orin Nano 8 GB, 111 frames (median) |
|---|---|---|
| Fine chain | 67 % of all frame time; ~47-56 windows per frame at 0.185 s; 79 % of windows go to candidates that end under 10 inliers | 5.1 s (mean 11.4) |
| CFOG + structural | 17 %; 2.5 s median, 4-5x what its FFT arithmetic predicts | 5.4 s |
| Token search | 10 %; DINO forward is only ~1/3 of it, the rest is correlation, re-rank, peaks | 3.7 s (mean 6.0) |
| Descriptors / fallback | 2 % / 2 % | 0.65 s / 34 s when it runs |
The NX at 15 W has 4 SMs at 612 MHz (half the Nano run's GPU) and 102 GB/s: DINO and LoFTR are compute-bound there, CFOG and the
correlations bandwidth-bound. Research digests behind every choice: `claude_work/speed_v2/papers/P1-P6` (local, not in the repo).

## Packages (switch: `nadirx/config.py` key, wired by `nadirx/speed_v2.py`)
| Key | Module | Versions (E = exact up to float rounding, C = changes results) | CPU-checked result | Expected gain (estimate) |
|---|---|---|---|---|
| `v2_corr` | coarse/rankers/tokcorr_v2.py | bmm (today); planar E; planar3m E; planar_tf32 C; half C; half_bf16 C; tile skip outside the circle E | exact <= 1e-7, top-200 identical; half 7.8e-5, 99.7 % top-200 | half: ~1.9x fewer bytes per correlation pass; tensor-core fp16 GEMM 3-4x on the product |
| `v2_rerank` | coarse/rankers/tokcorr_v2.py | torch (today); fused E (one kernel, never builds the 226 MB window tensor) | 7.5e-7, ties exact | removes ~0.45 GB of traffic + 8 launches per re-rank |
| `v2_cfog` | coarse/rankers/cfog_lean_v2.py | orig; lean E (one crop/canvas, no empty_cache, analytic circle, fused peaks + z, 1 sync); lean_rank E (9->7 / 8->6 channels: their exact span); lean_num E (+ pruned query FFTs, one-pass numerator); lean_stride C (variance on a stride grid); option pow2_fft | lean bit-identical; rank/num 1e-5, lists identical | 31->25 / 27->21 FFTs + the non-FFT overheads the profile will size |
| `v2_cfog` | coarse/rankers/cfog_approx_v2.py | ssd C (poor: 0.62 hit rate); ssd_zm C (1.00 agreement, 23 FFTs); cascade C (fine + struct only around the 4 m top-K); cascade_shared C | cascade agree1 0.97 synthetic | cascade ~4x on the 2 m FFTs |
| (bench only) | coarse/rankers/cfog_ncc_v2.py | full; tiled E (overlap-save); tiled_mixed C; tiled_graph E | 3.6e-6, peaks identical | modest: 0.65-0.9x bytes; peak memory 2.4 GB -> 40-170 MB per tile |
| `v2_fine` | nadirx/fine_v2.py | orig; exact E (lazy FPN, sparse fine head, query cache, strict skip of windows that cannot change the result); order C; cut C; slack C; crop_trunk C; schedule C (order + cut) | exact: same fits, nwin, early exit | replay: early stop 0.35-0.8 s/frame; cut with 70 % of hopeless candidates caught: ~21 windows/frame (37 %) |
| `v2_loftr` | nadirx/loftr_v2.py | orig; fused_attn; fused_layer; fused_fine; all (E in fp32; C under fp16 autocast) | 1e-6 at 4800 x 8 x 32; same matches fp32 | 5-15 ms of 117-150 ms per window |
| `v2_verify` | nadirx/verify_v2.py | cpu (today); torch E; fused E (one NCC kernel for 25 shifts x 9 channels x candidates) | |dz| 1.5e-5 over 46 cases, NaN parity | ~0.6-0.7 s -> 15-30 ms per call on the NX (up to 8 per frame) |
| `v2_search` | nadirx/search_v2.py | orig; exact E (fuller correlation passes, DINO batched by canvas size, one mask correlation per canvas). warp NOT built: real DINOv2 tokens of a 10 deg rotated canvas vs the warped token map: mean cosine 0.75 (p10 0.61), 0.62 at 30 deg (20 d1 photos) | identical spots, z, hyp | per level 4 -> 3 DINO calls, 4 -> 2 correlation passes, 18 -> 9 mask correlations; fallback 42 -> 13 calls (10 with sweep reuse, not wired yet) |
| `v2_dino` | coarse/rankers/dino_v2.py | orig; trim E (dense calls only: with drop_blank set, which main's config does, photo canvases keep the sparse path); trt_explicit: ONNX with explicit attention + start-up fidelity gate (tools/v2/check_trt_export.py finds fused attention in an ONNX) | real weights: cosine 1.0000000; ONNX vs torch 1e-6 | trim 1.6 % of DINO FLOPs dense, 8.4 % with the valid mask; TRT fp16 1.3-1.6x if features survive the gate |

Per-package details, math and what is unverified: `docs/speed_v2/<package>.md`.

## Start-up
`speed_v2.install` (called in `Pipeline.__init__`) builds every kernel module the enabled versions need, before the first frame, any CUDA-graph
capture (`fine_cuda_graph`) or the verify threads, and logs `speed_v2 kernels <module>: ok` or the error (that stage then runs torch).

## Switching on
A JSON overlay (`--config` / `$NADIRX_CONFIG`, or `--arm` in the PARAM eval scripts) with any of the keys, e.g.
`{"v2_corr": "planar", "v2_rerank": "fused", "v2_cfog": "lean_num", "v2_verify": "fused", "v2_fine": "exact"}` (= arm `v2_exact`).
At start-up the pipeline logs `speed_v2: ...` with what it switched on; a version that cannot be set up (no kernels, missing module) logs why
and that stage keeps its current code.

## Benchmarking (when a GPU is available; nothing is submitted yet)
1. `python bench/v2_all.py --json out.json` runs every package's benchmark at Orin-size shapes and records the device (SMs the grid really got,
   clocks, MPS %, CPU affinity). `--tiny` runs every code path on a CPU (all packages pass this now).
2. PARAM, one card: `sbatch -w <idle node> tools/param/speed_v2.sbatch`: kernels + GPU parity (`bench/v2_all.py --sizes tiny` on the GPU: every
   v2 kernel module built by NVRTC, header `kernels` = ok or the error, each package's diff vs its torch reference), the CPU-shim tests, whole
   card, Orin emulation (MPS 5 % + 4 cores; read `sm_used` first: it must be 4), then the CFOG section profile (nsys if present).
   `tests/check_*_v2.py` compile the kernel source for the CPU (indexing and maths), never through NVRTC: GPU parity rests on step 2's diffs.
3. Accuracy A/B: `sbatch -w <idle node> tools/param/speed_v2_ab.sbatch` (arms in `tools/param/arms/v2_*.json`, base = this code at defaults,
   report = `tools/merged_report.py` rules: no new wrong answers, no sign-test loss, no new false accepts on truth-masked runs). Hours per arm:
   pick ARMS; smoke with `N=3 ARMS=v2_exact SETS=d1raw`. Fine-stage arms must be judged on points within the clock, not ms per window.
4. Whole-frame latency under emulation: `sbatch -w <idle node> tools/param/speed_v2_emu.sbatch` (one worker, MPS + 4 cores, 27 s clock,
   first 100 d1raw frames, arms base / v2_exact / v2_all_fast; prints points, answered, wrong, s/frame and the coarse / fine split per arm).
   This is the number that matters; step 2 only ranks components.
5. Jetson: `bash tools/jetson/speed_v2.sh <out>` (power mode, clocks, checks on sm_87, the bench beside tegrastats, CFOG profile).

Order to read results: (a) header `kernels` all "ok" and the small-size GPU diffs near zero (a module that failed to build makes its rows a
torch fallback: "same answer, no speed-up" then means nothing), (b) `sm_used`, (c) CFOG section profile (where
the unexplained 4-5x goes), (d) per-version ms at emulation, (e) the A/B for every result-changing version before it is switched on.

## CPU checks (all pass on the laptop)
`tests/check_speed_v2.py`, `check_tokcorr_v2.py`, `check_cfogncc_v2.py`, `check_cfoglean_v2.py` (run in the foreground: the CPU shim is slow),
`check_speed_v2_combo.py` (the switches together: coarse lists identical to the defaults, fine + LoFTR install together), `check_cfogapprox_v2.py`, `check_loftr_v2.py`, `check_fine_v2.py`, `check_verifyz_v2.py`, `check_search_v2.py`, `check_dino_v2.py`.

## Found on the way (not changed here)
- `nadirx/config.py` on main has `drop_blank=1` (sparse DINO on), while `report/edge_speedups.txt` describes the shipped configuration as
  "sparse DINO off". Check which one the frozen submission used before reading any DINO timing.
- `nadirx/coarse.py` passes the device as the string "cuda", so CFOG's `torch.cuda.empty_cache()` runs after every check on the board
  (re-allocating ~2.4 GB three times per frame); `v2_cfog=lean*` removes it.
- Rejected after measurement: token-map warping (drift above), plain cosine CFOG scoring `ssd` (hit rate 0.62 vs 0.95), tiled CFOG as a speed
  lever (bytes 0.65-0.9x only), fp16 numerator for CFOG (adds work: the variance path needs fp32 spectra anyway).
