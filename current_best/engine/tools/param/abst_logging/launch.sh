#!/bin/bash
# Start NW logging workers on one GPU of THIS node (run it inside a Slurm allocation or step that can see the GPU), with MPS so the workers'
# kernels run side by side. Waits for them. When the whole queue is done, runs the fit here if FIT=1 (CPU, uses the allocation's cores).
#   launch.sh GPU NW        env: ROOT, FIT=1, FIT_PROCS (default 24)
B=/scratch/yashm.iitp/full_v; ROOT=${ROOT:-$B/abst}; GPU=$1; NW=${2:-12}
# ONE plain MPS daemon per node, never restricted with CUDA_VISIBLE_DEVICES: the server numbers only the devices it was started with, so a
# daemon limited to GPU 1 makes the clients' CUDA_VISIBLE_DEVICES=1 point at nothing. MPS_OUTER=1: the calling job started it and exported the dirs.
if [ "${MPS_OUTER:-0}" != 1 ]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_abst_$(hostname)/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_abst_$(hostname)/log
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then echo "MPS on"; else echo "MPS off"; unset CUDA_MPS_PIPE_DIRECTORY; fi
  trap 'echo quit | nvidia-cuda-mps-control 2>/dev/null || true' EXIT
fi
echo "$(date +%T) $(hostname): $NW workers on gpu $GPU"
for w in $(seq 0 $((NW - 1))); do ROOT=$ROOT bash "$(dirname "$0")/worker.sh" "$GPU" "$w" & sleep 2; done
wait
n=$(wc -l < "$ROOT/tasks.tsv"); d=$(ls "$ROOT/done" | wc -l); f=$(ls "$ROOT/failed" | wc -l)
echo "$(date +%T) tasks: $n, done $d, failed $f"
if [ "${FIT:-0}" = 1 ] && [ $((d + f)) -ge "$n" ]; then
  echo "queue complete: fitting"
  /scratch/yashm.iitp/envs/nadir/bin/python "$(dirname "$0")/fit.py" "$ROOT" "${FIT_PROCS:-24}" > "$ROOT/fit.log" 2>&1 && echo "fit done" || echo "fit FAILED, see $ROOT/fit.log"
fi
