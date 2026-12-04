#!/bin/bash
# Entry point for the team's Orin NX queue (github.com/atoms-matter/orin_maxing, cmd mode). The board runs it in docker with
# --network none, a read-only root, /tmp as an 8 GB tmpfs and HOME=/tmp. Mounts (read-only): /code = this repo, /data/bundle = weights,
# torch hub cache, the 60 d1raw frames and the PARAM d1 config; /data/pre = the d1 map store; /data/fine = the fine reference
# (the map store's fine/ is a link on PARAM, so it is rebuilt here). Everything is written to /out.
#   bash /code/tools/jetson/orin_job.sh smoke        # Nano smoke: preflight + kernel parity, no timing
#   bash /code/tools/jetson/orin_job.sh full         # NX: preflight, component bench, whole-frame ABBA test (base, ar7, ar7, base)
# Env: N (60), ARMS ("base ar7"), ORDER (abba), STEPS ("preflight bench frames")
set -u
MODE=${1:-full}
D=/tmp/geoloc_data; mkdir -p $D/d1_pre /out
for x in weights hub sets param_config.json; do ln -sfn /data/bundle/$x $D/$x; done
for x in /data/pre/*; do [ "$(basename $x)" = fine ] && [ -d /data/fine ] && continue; ln -sfn $x $D/d1_pre/; done
[ -d /data/fine ] && ln -sfn /data/fine $D/d1_pre/fine       # else the store's own fine/ (teammate layout) is linked above
[ -d /data/rawmap ] && ln -sfn /data/rawmap $D/rawmap      # a store whose map.vrt points at ../rawmap (teammate layout)
[ -d /data/onnx ] && ln -sfn /data/onnx $D/onnx        # optional data mount "onnx": TensorRT parts exported on PARAM (the image cannot export: no onnx module)
[ -d /data/set ] && export SET_DIR=/data/set      # optional data mount "set": test on that set instead of the first 60 d1raw frames
export DATA=$D PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$(dirname "$0")/../.."      # the engine root (/code in MVP_Orin; /code/current_best/engine in final-dance)
{ echo "== $(date) mode $MODE"; cat COMMIT.txt 2>/dev/null; ls -la $D $D/d1_pre; } > /out/layout.txt 2>&1
python3 tools/jetson/make_board_config.py $D 2>&1 | tee /out/config.txt || { echo "STOP: bundle incomplete"; exit 2; }
cp $D/board_config.json /out/ 2>/dev/null
bash tools/jetson/preflight.sh 2>&1 | tee /out/preflight.txt; pf=${PIPESTATUS[0]}
cp /tmp/preflight_parity.* /out/ 2>/dev/null
[ $MODE = smoke ] && exit $pf
[ $pf = 0 ] || { echo "STOP: preflight failed, no timing run (see /out/preflight.txt)"; exit 3; }
STEPS=${STEPS:-"preflight bench frames"}
case " $STEPS " in *" bench "*) bash tools/jetson/speed_v2.sh /out/bench 2>&1 | tee /out/bench.txt ;; esac
case " $STEPS " in *" trt "*) mkdir -p /out/trt; python3 tests/check_trt.py --onnx $D/onnx --cache /tmp/nadirx_trt --fp32-layers norm 2>&1 | tee /out/trt/check_trt.txt ;; esac      # engines vs PyTorch (needs /data/onnx)
case " $STEPS " in *" frames "*) OUT=/out/frames bash tools/jetson/frames.sh 2>&1 | tee /out/frames.txt ;; esac
echo "orin_job done $(date)"
