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

## Board results on the 60 slowest d1 frames (2 Dec 2026, Orin NX 16 GB, 15 W, 27 s engine budget)

The frames are the 60 slowest of the 500-frame d1 run of `endterm_ours_no_abstention` on the board, ranked by seconds and then coarse time.
- 54 of them are below 150 m.
- On these frames the board scores 0.303 against 0.677 at full speed on PARAM: 224 of the 280 points the board loses on the whole set.
- Per frame, all runs: [`slow60_board_runs.csv`](slow60_board_runs.csv).

| run | points (of 600) | accuracy | mean s / frame | frames over 30 s |
|---|---|---|---|---|
| PARAM A100, no time pressure (ceiling) | 406 | 0.677 | 11.7 | 0 |
| final-dance `endterm_ours_no_abstention`, board | 182 | 0.303 | 29.1 | 24 |
| final-dance `endterm_fast`, board | 282 | 0.470 | 25.2 | 0 |
| MVP_Orin base, descriptors off, board | 280 | 0.467 | 24.8 | 0 |
| MVP_Orin ar7, board | 306 | 0.510 | 22.3 | 0 |
| MVP_Orin ar7 + tiled CFOG NCC, board | 306 | 0.510 | 21.7 | 0 |
| MVP_Orin ar7 + tiled NCC on the final-dance d1 store, board | 272 | 0.453 | 21.8 | 0 |

- **No wrong answers** in any run.
- **`endterm_fast` against as-is:** +100 points (+100 / -0). Token search 15.3 -> 4.9 s (median), fine matching 2.5 -> 11.5 s.
- **What remains to the ceiling:** frames whose coarse z is low (3-5). Fine matching must confirm them before the 27 s budget, or they end in a fallback that cannot finish on the board.

### Per frame (points / seconds; sorted by altitude)

| # | frame | alt m | PARAM | final-dance as-is | final-dance fast | MVP ar7 + tiled |
|---|---|---|---|---|---|---|
| 1 | ec109144 | 100 | 0 / 13.7 | 0 / 32.5 | 0 / 27.9 | 0 / 26.8 |
| 2 | e644b638 | 100 | 10 / 3.6 | 0 / 32.4 | 0 / 28.0 | 0 / 28.5 |
| 3 | bf7ec0f0 | 100 | 10 / 4.5 | 10 / 29.1 | 10 / 22.6 | 10 / 15.3 |
| 4 | 920fbb38 | 100 | 10 / 3.8 | 10 / 28.7 | 10 / 20.9 | 10 / 13.4 |
| 5 | bbf53484 | 100 | 0 / 21.8 | 0 / 26.8 | 0 / 28.7 | 0 / 28.5 |
| 6 | cef4c088 | 100 | 10 / 4.0 | 6 / 26.8 | 6 / 25.4 | 10 / 11.6 |
| 7 | 1d6b7814 | 101 | 0 / 19.2 | 0 / 32.5 | 0 / 28.1 | 10 / 25.6 |
| 8 | 2624bd33 | 101 | 6 / 21.1 | 6 / 27.1 | 6 / 25.6 | 6 / 18.3 |
| 9 | 602b288e | 101 | 10 / 3.0 | 0 / 26.8 | 10 / 22.5 | 10 / 12.7 |
| 10 | 1dbf5118 | 101 | 0 / 20.9 | 0 / 26.8 | 0 / 29.6 | 10 / 26.0 |
| 11 | 15169c3a | 101 | 0 / 19.6 | 0 / 32.4 | 0 / 28.1 | 0 / 27.2 |
| 12 | 33f23756 | 101 | 10 / 3.3 | 0 / 28.9 | 10 / 21.2 | 10 / 15.1 |
| 13 | a15f911d | 101 | 0 / 20.0 | 0 / 32.7 | 10 / 23.0 | 0 / 28.5 |
| 14 | 04008516 | 104 | 10 / 3.2 | 10 / 26.9 | 10 / 21.6 | 10 / 14.4 |
| 15 | 65ba4369 | 104 | 10 / 3.9 | 10 / 26.9 | 10 / 23.5 | 10 / 14.5 |
| 16 | c27ef218 | 106 | 10 / 19.0 | 0 / 26.9 | 10 / 22.1 | 10 / 14.5 |
| 17 | 133dd2ed | 107 | 10 / 16.7 | 0 / 32.5 | 0 / 28.7 | 10 / 13.8 |
| 18 | 325e2578 | 107 | 0 / 23.1 | 0 / 26.8 | 0 / 28.5 | 0 / 28.5 |
| 19 | bd2ab551 | 108 | 0 / 27.0 | 0 / 32.8 | 0 / 28.2 | 0 / 27.9 |
| 20 | 6d139d6d | 108 | 10 / 2.8 | 10 / 26.9 | 10 / 20.6 | 10 / 14.2 |
| 21 | 3ed64e70 | 108 | 10 / 16.1 | 0 / 32.8 | 0 / 28.1 | 0 / 27.9 |
| 22 | 149c7517 | 109 | 10 / 3.6 | 10 / 27.0 | 10 / 25.6 | 10 / 20.9 |
| 23 | 085ccaa5 | 109 | 10 / 3.7 | 10 / 26.9 | 10 / 20.5 | 10 / 12.3 |
| 24 | a593afc2 | 109 | 0 / 16.5 | 0 / 26.8 | 0 / 27.2 | 0 / 27.7 |
| 25 | 7bd28bba | 109 | 10 / 3.6 | 10 / 26.8 | 10 / 22.5 | 10 / 14.4 |
| 26 | 586921f2 | 109 | 10 / 14.8 | 0 / 28.1 | 0 / 28.1 | 0 / 27.9 |
| 27 | 763b07f3 | 109 | 10 / 3.9 | 10 / 27.0 | 10 / 22.4 | 10 / 15.2 |
| 28 | 16a9fa85 | 109 | 10 / 3.5 | 10 / 26.9 | 10 / 20.6 | 10 / 16.7 |
| 29 | a6deab14 | 109 | 10 / 3.8 | 10 / 26.8 | 10 / 21.3 | 10 / 13.2 |
| 30 | 5bb87dc8 | 110 | 10 / 4.3 | 10 / 26.9 | 10 / 23.5 | 10 / 16.3 |
| 31 | 0399d306 | 110 | 10 / 14.6 | 0 / 32.6 | 0 / 27.3 | 10 / 13.8 |
| 32 | 176cc545 | 110 | 10 / 22.8 | 0 / 26.8 | 0 / 27.5 | 0 / 28.1 |
| 33 | f780df0b | 110 | 10 / 4.1 | 10 / 29.3 | 10 / 22.8 | 10 / 14.8 |
| 34 | 46639cbf | 110 | 0 / 21.2 | 0 / 32.7 | 0 / 28.9 | 0 / 28.2 |
| 35 | ad75bc09 | 110 | 10 / 16.8 | 0 / 32.8 | 10 / 22.3 | 10 / 13.4 |
| 36 | 1296d798 | 110 | 10 / 3.2 | 0 / 26.8 | 10 / 21.3 | 10 / 14.8 |
| 37 | 425e9c90 | 120 | 0 / 21.1 | 0 / 31.2 | 0 / 26.9 | 0 / 27.4 |
| 38 | bf15a505 | 120 | 0 / 26.9 | 0 / 27.6 | 0 / 27.6 | 0 / 28.3 |
| 39 | eccfeb48 | 120 | 0 / 22.9 | 0 / 31.5 | 0 / 27.7 | 0 / 27.8 |
| 40 | edb1df79 | 120 | 0 / 19.2 | 0 / 31.3 | 0 / 26.8 | 0 / 27.1 |
| 41 | ce780223 | 120 | 10 / 16.8 | 0 / 31.2 | 0 / 27.7 | 0 / 27.6 |
| 42 | 271f7a48 | 120 | 0 / 24.4 | 0 / 31.9 | 0 / 27.4 | 0 / 27.4 |
| 43 | 9991a5d9 | 120 | 0 / 19.5 | 0 / 26.8 | 0 / 27.1 | 0 / 27.8 |
| 44 | 2901366e | 121 | 0 / 22.9 | 0 / 31.4 | 0 / 27.1 | 0 / 27.4 |
| 45 | a804c33d | 126 | 0 / 23.9 | 0 / 30.6 | 0 / 27.6 | 0 / 27.1 |
| 46 | 439c1690 | 126 | 10 / 4.7 | 0 / 31.4 | 0 / 27.9 | 0 / 27.2 |
| 47 | 54e5d753 | 127 | 10 / 3.4 | 10 / 26.8 | 10 / 20.4 | 10 / 15.9 |
| 48 | 882b1bfd | 130 | 10 / 3.7 | 0 / 31.0 | 10 / 23.6 | 10 / 18.7 |
| 49 | 739c7030 | 131 | 10 / 4.3 | 0 / 30.2 | 0 / 27.4 | 0 / 28.4 |
| 50 | 1b4d2271 | 136 | 0 / 20.7 | 0 / 30.5 | 0 / 27.0 | 10 / 18.3 |
| 51 | 8e8987de | 142 | 10 / 2.9 | 0 / 28.6 | 0 / 26.8 | 0 / 27.8 |
| 52 | 57f3e1ef | 144 | 10 / 3.5 | 0 / 30.3 | 10 / 22.8 | 0 / 27.5 |
| 53 | 82d3e1fc | 146 | 10 / 3.7 | 0 / 27.5 | 0 / 27.0 | 10 / 15.7 |
| 54 | 57ae66a8 | 150 | 10 / 11.7 | 0 / 28.4 | 0 / 27.4 | 0 / 26.9 |
| 55 | 9d78fb01 | 150 | 10 / 3.3 | 10 / 27.8 | 10 / 21.4 | 10 / 17.7 |
| 56 | f91b818d | 150 | 10 / 3.6 | 0 / 30.4 | 10 / 22.2 | 0 / 27.5 |
| 57 | b49af0de | 150 | 10 / 3.3 | 0 / 28.5 | 10 / 21.5 | 0 / 27.9 |
| 58 | 33708e0d | 150 | 10 / 19.7 | 0 / 29.7 | 0 / 27.2 | 0 / 27.5 |
| 59 | 8c2c3332 | 150 | 10 / 3.3 | 10 / 26.8 | 10 / 22.3 | 10 / 21.3 |
| 60 | 148855c2 | 250 | 10 / 3.9 | 10 / 26.8 | 10 / 24.4 | 10 / 13.4 |

### CSV columns

`n, frame, alt_m`, then for each run `<run>_points, <run>_seconds, <run>_err_m, <run>_path`.
- `err_m` is empty when there was no answer.
- `path` is how the frame ended: `fine` = fine-matching answer, `last` = previous answer reused, `fallback` / `coarse_guess` / `flat_guard` = no answer.

**Runs:**
- `param_fullspeed`: PARAM A100, no clock pressure.
- `fd_asis_board`: final-dance as-is.
- `fd_fast_board`: final-dance + `fft_cache` + `corr_batch 8`.
- `mvp_base_board`, `mvp_ar7_board`, `mvp_ar7_tiled_board`: the MVP_Orin engine with the speed_v2 versions, descriptors off, on its own d1 store.
- `mvp_ar7_tiled_fdstore_board`: the same on the final-dance d1 store.

## Update 3 Dec 2026: back to PCA 128
`dims` is 128 again and `last_answer_z` is 6.0 (the value tuned for 128), reverting the PCA-64 change of PR #5 on this branch.
- **Why:** on the 60 slow d1 frames, PCA 64 gave the only wrong answer in all our board runs (`ce780223`, -20): its coarse confidence rose to z 6.21 on a spot 3 km off, above even the old 6.0 threshold, so the threshold change was not the cause.
- **What 64 gave:** token search 4.9 -> 3.4 s and half the token store, but 272 against 282 points on those frames, and the saved coarse time did not turn into points.
- **The 128 -> 64 store loader** (first 64 channels of a 128 store) stays: it only acts when a store has more channels than `dims`.
- **Board numbers above:** every run in this document up to 2 Dec 20:00 used PCA 128 except those marked PCA 64 (`J0024`, `J0025`, `J0027`, `J0029`).
