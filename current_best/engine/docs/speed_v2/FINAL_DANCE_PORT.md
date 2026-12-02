# speed_v2 in final-dance (branch speed-port)

The speed_v2 stage versions were built on the MVP_Orin engine and measured on the Orin NX at 15 W. This branch is final-dance `main` (4481544) with all of them added.

**Every new setting defaults to off.** With an existing arm, the pipeline runs exactly as before.

## What was added
- **New modules (self-contained):**
  - `coarse/rankers/{tokcorr_v2, cfog_lean_v2, cfog_ncc_v2, cfog_approx_v2, dino_v2}.py`
  - `nadirx/{speed_v2, search_v2, fine_v2, loftr_v2, verify_v2}.py`
  - `cuda_ops/v2_*` (NVRTC kernels with a CPU shim for tests)
- **Tests, benches and docs:**
  - `tests/check_*_v2.py`, `tests/check_speed_v2*.py`, `tests/_ref_loftr/`, `tests/fakenet.py`, `tests/check_trt.py`
  - `bench/v2_*.py`
  - `docs/speed_v2/`
- **Board scripts:** `tools/jetson/` (preflight, frames runner, team queue entry `orin_job.sh`, board config rewrite).

## Hooks into final-dance files
- **`nadirx/pipeline.py`:**
  - `speed_v2.install(self, cfg, log)` after the fine chain is built. It reads the `v2_*` keys, installs each version and builds the needed kernels at start-up. A failure only logs.
  - `fallback_min_s` (default 0.5 = as before).
- **`nadirx/coarse.py`:**
  - `desc_off` is the same as final-dance's own `no_desc`.
  - `cfog_skip_z` (default None): skip CFOG / structural when the token sweep's z is at least this.
- **`nadirx/config.py`:** the new keys with their off defaults.
- **`nadirx/trt.py`:** optional fp32 pinning of norm layers (`trt_fp32`). Not useful: the DINO engine still fails fidelity.
- **`nadirx/fine_v2.py`:** turns itself off when `NADIR_COARSE_ONLY`, `NADIR_SUBCELL` or `NADIR_FIT_DIRECT` is set. Those change MINIMA's matching inside `QueryCacheMinima`, and the v2 matcher does not reproduce them.

## Arms
- **`endterm_fast`** = `endterm_ours_no_abstention` + `fft_cache: true`, `corr_batch: 8`.
  - Board J0018, 60 slowest d1 frames: 182 -> 282 points, token search 15.3 -> 4.9 s, 0 frames over 30 s (was 24), peak RAM 10.8 GB.
  - `fine_cuda_graph` stays off: it ran out of GPU memory on the NX.
- **`endterm_fast_v2`** = `endterm_fast` + `v2_cfog lean_num` with `ncc auto` (exact; CFOG 6.4 -> 3.4 s on the board in MVP_Orin), `v2_rerank fused`, `v2_search exact`, `v2_corr half_bf16` and `v2_verify fused`.
  - Not yet run on the board in final-dance.

## Checks
All 11 CPU checks pass in this tree:
- `tests/check_speed_v2.py`, `check_speed_v2_combo.py`
- `check_tokcorr_v2.py`, `check_search_v2.py`, `check_cfoglean_v2.py`, `check_cfogncc_v2.py`
- `check_verifyz_v2.py`, `check_dino_v2.py`, `check_loftr_v2.py`, `check_fine_v2.py`

They use small fake inputs. The board run of `endterm_fast_v2` is the real test.
