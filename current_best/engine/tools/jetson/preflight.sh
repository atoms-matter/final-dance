#!/bin/bash
# Run on the Orin before any test (2 min, no timing). Prints OK / FAIL per item and exits non-zero on any FAIL.
#   bash tools/jetson/preflight.sh            (DATA defaults to ~/geoloc_data)
# Checks: JetPack + power mode (15 W expected), torch with CUDA on sm_87, the NVRTC kernels build and match torch (small sizes),
# python packages, TensorRT (optional), the bundle files, the board config, disk and memory.
PY=${PY:-python3}; DATA=${DATA:-$HOME/geoloc_data}
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd $REPO; export PYTHONPATH=$REPO
fail=0; ok() { echo "OK    $*"; }; bad() { echo "FAIL  $*"; fail=1; }; warn() { echo "WARN  $*"; }
export TORCH_HOME=$DATA          # the bundle keeps torch hub's cache in $DATA/hub (DINOv2 code + weights, offline)
cat /etc/nv_tegra_release 2>/dev/null | head -1 || warn "not a Jetson? (/etc/nv_tegra_release missing)"
m=$(nvpmodel -q 2>/dev/null | head -1); echo "power mode: ${m:-unreadable}"
echo "$m" | grep -qiE "15W|MODE_15" && ok "15 W mode" || warn "not in 15 W mode: the target is 15 W (sudo nvpmodel -m <15 W id>; list with nvpmodel -p --verbose)"
$PY - <<'EOF' && ok "torch + CUDA" || bad "torch + CUDA (install NVIDIA's JetPack torch wheel)"
import torch
assert torch.cuda.is_available(), "no CUDA"
p = torch.cuda.get_device_properties(0)
print(f"      torch {torch.__version__} cuda {torch.version.cuda}: {p.name}, sm_{p.major}{p.minor}, {p.multi_processor_count} SMs, {p.total_memory/2**30:.1f} GB")
assert (p.major, p.minor) == (8, 7), "expected sm_87 (Orin)"
EOF
# scipy is only used by abstain/ (off by default) and the board image has none, so it is not checked
for m in cv2 numpy pandas rasterio; do $PY -c "import $m" 2>/dev/null && ok "python: $m" || bad "python: $m missing (pip install -r requirements.txt)"; done
$PY -c "import tensorrt as t; print('      tensorrt', t.__version__)" 2>/dev/null && ok "TensorRT (DINO engine test possible)" || warn "no tensorrt python module: the DINO TensorRT test is skipped"
for f in d1_pre/manifest.json d1_pre/tokens d1_pre/fine/reference_map/d1/ref.tif weights/ckpt.pt weights/boq_main.pt weights/megaloc_main.pt \
         weights/minima_loftr_ft_s250.ckpt weights/MINIMA hub/facebookresearch_dinov2_main hub/checkpoints/dinov2_vitb14_pretrain.pth sets/d1raw/keys.txt; do
  [ -e $DATA/$f ] && ok "bundle: $f" || bad "bundle: $f missing (tools/jetson/fetch_bundle.sh)"; done
n=$(ls $DATA/sets/d1raw/images 2>/dev/null | wc -l); [ "$n" -ge 1 ] && ok "frames: $n" || bad "frames: none"
[ -f $DATA/board_config.json ] && ok "board_config.json" || bad "board_config.json (python3 tools/jetson/make_board_config.py $DATA)"
echo "disk: $(df -h $DATA | tail -1)"; echo "memory: $(free -g | awk '/Mem/{print $2" GB total, "$7" GB available"}')"
echo "== kernels: NVRTC build for sm_87 + parity against torch at small sizes"
$PY bench/v2_all.py --sizes tiny --reps 1 --json /tmp/preflight_parity.json > /tmp/preflight_parity.log 2>&1
grep -E "KERNEL BUILD FAILED|v2_all done|FAILED" /tmp/preflight_parity.log
grep -q "9/9 packages ok" /tmp/preflight_parity.log && ! grep -q "KERNEL BUILD FAILED" /tmp/preflight_parity.log && ok "kernels + parity" || bad "kernels + parity (see /tmp/preflight_parity.log)"
[ $fail = 0 ] && echo "PREFLIGHT OK: next bash tools/jetson/frames.sh" || echo "PREFLIGHT FAILED"
exit $fail
