# Testing speed_v2 on the real Orin NX

Goal: the per-frame time of today's code against the speed_v2 versions **on the board**, at 15 W, under the 27 s clock, with the
same answers. PARAM only emulated the NX (4 A100 SMs at 1.41 GHz against the NX's 4 SMs at 612 MHz), so these are the first real numbers.

## 0. What the board needs

- JetPack 6 (or 5) with NVIDIA's Jetson torch wheel (CUDA), plus `pip install -r requirements.txt` (cv2, numpy, pandas, rasterio, scipy).
- About 30 GB free on the NVMe for the bundle.
- SSH from the Mac. Add a `Host orin` entry to `~/.ssh/config`, or set `BOARD_HOST=<name>` for the copy script.

## 1. Copy code and data (from the Mac)

```
bash tools/jetson/fetch_bundle.sh param    # PARAM -> ~/orin_bundle, about 26 GB, resumable
bash tools/jetson/fetch_bundle.sh board    # code -> board:~/inference_optimisations, bundle -> board:~/geoloc_data, writes board_config.json
```

The bundle contains:
- the d1 map store, including its fine reference map (ref.tif, 12 GB)
- the weights: maplora, stock heads, BoQ, MegaLoc, MINIMA-LoFTR
- the torch hub cache, so DINOv2 loads offline
- the first 60 d1raw frames, with their metadata

`make_board_config.py` rewrites every PARAM path in the d1 config to point at the bundle, and refuses if any file is missing.

## 2. Preflight on the board (about 2 min)

```
cd ~/inference_optimisations && bash tools/jetson/preflight.sh
```

It checks:
- the power mode, and warns if the board is not in 15 W mode
- torch with CUDA on sm_87
- the Python packages
- TensorRT (optional)
- every bundle file
- the NVRTC build of all v2 kernels, plus the GPU parity check (9/9 must pass)

## 3. Component benchmark (about 20-30 min)

```
bash tools/jetson/speed_v2.sh
```

- Runs every version of every stage at real sizes, with tegrastats logging alongside.
- Profiles the CFOG stage.
- If TensorRT is present: exports the four TensorRT parts with the team's `tools/export_onnx.py`, checks DINO's ONNX for fused attention, and runs `tests/check_trt.py` (engine against PyTorch: cosine and speed).

## 4. Whole-frame test (about 1 h at 15 W)

```
bash tools/jetson/frames.sh                         # base, ar7, ar7, base (ABBA) on 60 frames
N=20 ORDER=once bash tools/jetson/frames.sh         # quick look first (~10 min)
ARMS="base ar7 ar3" bash tools/jetson/frames.sh     # also ar3 (= ar7 without bf16 correlation)
```

- The ABBA order puts heat-up and clock drift on both sides equally.
- Before each run, the page cache is dropped if passwordless sudo allows it.
- The output in `~/speed_v2_out/frames_<time>/` has three parts:
  - for each arm: median and mean s/frame, frames over 27 s and 30 s, points, wrong answers, the stage medians, and mean board power (`VDD_IN`)
  - for each arm against base, on the same frames: the median per-frame time ratio, the points, and the number of frames whose points changed
  - `summary.json`, the per-frame `.jsonl` files and the tegrastats logs

Set the power mode before running (`sudo nvpmodel -m <15 W id>`) and say whether `jetson_clocks` was on. The script records both but changes neither.

## Arms

| arm | what | PARAM emulation (60 frames) |
|---|---|---|
| base | today's code | 6.83 s median, 534 pts |
| ar3 | exact versions + planar3m correlation + fine schedule | 5.56 s, 538 pts |
| ar7 | ar3 + bf16 correlation (best) | 5.39 s, 538 pts |
| v2_exact | only versions that keep answers | 6.51 s (100-frame run) |

## After the run

Copy `~/speed_v2_out/...` back and make a run folder `runsandexps/runs/<date>_orin-speed-v2/` with a README (what, result, resources,
caveats) and the logs, and add a line to `runsandexps/runs.md`, as AGENTS.md asks.
