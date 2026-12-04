#!/bin/bash
# speed_v2 on a Jetson (the NX in 15 W mode is the target; an Orin Nano with a custom 2-TPC / 612 MHz mode is the closest stand-in).
# Records the power mode and clocks, builds every v2 kernel by NVRTC for sm_87 and checks it against torch at small sizes, then bench/v2_all.py,
# with tegrastats running beside it, then the CFOG section profile (under nsys if JetPack's nsys is installed).
#   bash tools/jetson/speed_v2.sh /path/to/out
# Do not run jetson_clocks unless the organisers allow it in the evaluation (it pins clocks at the mode's maxima: record runs both ways).
set -o pipefail
OUT=${1:-$HOME/speed_v2_out/$(date +%Y%m%d_%H%M%S)}
PY=${PY:-python3}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p $OUT
cd $REPO
DATA=${DATA:-$HOME/geoloc_data}
export PYTHONPATH=$REPO TORCH_HOME=$DATA
{
  echo "== $(date)"; cat /etc/nv_tegra_release 2>/dev/null
  sudo -n nvpmodel -q 2>/dev/null || nvpmodel -q 2>/dev/null || echo "nvpmodel: not readable"
  sudo -n jetson_clocks --show 2>/dev/null || echo "jetson_clocks --show: needs sudo"
  cat /sys/devices/gpu.0/devfreq/*/cur_freq 2>/dev/null | head -1 | sed 's/^/gpu cur_freq /'
  free -m; df -h / | tail -1
  $PY -c "import torch, cv2; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cv2', cv2.__version__); p = torch.cuda.get_device_properties(0); print(p.name, p.multi_processor_count, 'SMs')"
} > $OUT/board.txt 2>&1
cat $OUT/board.txt

(tegrastats --interval 500 > $OUT/tegrastats.log 2>&1 &)
echo "== kernels (NVRTC for sm_87) + GPU parity at small sizes"
$PY bench/v2_all.py --sizes tiny --reps 1 --json $OUT/v2_gpu_parity.json > $OUT/v2_gpu_parity.log 2>&1
grep -E "KERNEL BUILD FAILED|v2_all done|^== " $OUT/v2_gpu_parity.log

echo "== bench (board defaults)"
$PY bench/v2_all.py --json $OUT/v2_board.json --reps ${REPS:-10} > $OUT/v2_board.log 2>&1; tail -3 $OUT/v2_board.log

if [ -f bench/v2_cfoglean.py ]; then
  echo "== CFOG section profile"
  if command -v nsys >/dev/null; then
    nsys profile -t cuda,nvtx,osrt -o $OUT/cfog --force-overwrite true $PY bench/v2_cfoglean.py --pow2 --json $OUT/cfoglean_profile.json > $OUT/cfoglean_profile.log 2>&1
  else
    $PY bench/v2_cfoglean.py --pow2 --json $OUT/cfoglean_profile.json > $OUT/cfoglean_profile.log 2>&1
  fi
  tail -20 $OUT/cfoglean_profile.log
fi
if $PY -c "import tensorrt" 2>/dev/null && [ -f $DATA/board_config.json ]; then
  echo "== TensorRT: export the 4 parts to ONNX (team code tools/export_onnx.py), build fp16 engines, compare with PyTorch (tests/check_trt.py)"
  if [ -f $DATA/onnx/dino.onnx ]; then echo "   ONNX shipped with the data: $DATA/onnx"; else
  $PY tools/export_onnx.py --config $DATA/board_config.json --out $DATA/onnx > $OUT/trt_export.log 2>&1 || echo "   export FAILED: $OUT/trt_export.log"
  fi
  $PY tools/v2/check_trt_export.py $DATA/onnx/dino.onnx > $OUT/trt_dino_ops.log 2>&1; tail -3 $OUT/trt_dino_ops.log   # needs the onnx module (not in the board image): checked on PARAM at export
  $PY tests/check_trt.py --onnx $DATA/onnx --cache $DATA/trt_cache > $OUT/trt_check.log 2>&1; tail -12 $OUT/trt_check.log
else
  echo "== TensorRT: skipped (no tensorrt module or no board config)"
fi
pkill -f "tegrastats --interval 500" 2>/dev/null
echo "done: $OUT"
