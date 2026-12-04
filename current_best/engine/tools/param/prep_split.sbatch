#!/bin/bash
# One stage of a split map preprocessing (nadirx/preprocess.py): STAGE=prep | build | finish. Submit all three with tools/param/prep_split.sh.
# build: this array task runs PER_NODE shards (shard i = task x PER_NODE + k of NODES x PER_NODE), spread over the node's GPUs, under one MPS daemon.
#SBATCH -J ideaforge_prep
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1
#SBATCH -t 24:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%A_%a.out
set -eo pipefail
B=/scratch/yashm.iitp/full_v
export REPO=${REPO:-$B/repo_prep2}
PY=${PYTHON:-/scratch/yashm.iitp/envs/nadir/bin/python}
export TORCH_HOME=$B/weights/torch PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP:-2} GDAL_CACHEMAX=512 GTIFF_MAX_CUMULATED_MEM_USAGE=200000000
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps
cd "$REPO"
P=("$PY" -m nadirx.preprocess --map "$MAP" --out "$OUT" --config "$CFG" --bank "${BANK:-auto}")
echo "$STAGE on $(hostname) $(date +%T)"
case $STAGE in
  prep) "${P[@]}" --stage prep ;;      # includes the offline DEM cut from models/dem
  finish) "${P[@]}" --stage finish ;;
  build)
    source tools/param/mps_once.sh
    S=${PER_NODE:-6}; N=$((S * NODES)); NG=$(nvidia-smi -L | wc -l)
    ( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ') ram_used_gb $(free -g | awk 'NR==2{print $3}') cpu_idle $(top -b -n1 | awk '/^%Cpu/{print $8}')"; sleep 60; done ) > "$OUT/usage_${SLURM_ARRAY_TASK_ID}.log" 2>&1 &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true' EXIT
    pids=()
    for k in $(seq 0 $((S - 1))); do
      i=$((SLURM_ARRAY_TASK_ID * S + k))
      (
        if CUDA_VISIBLE_DEVICES=$((k % NG)) "${P[@]}" --stage build --shard "$i/$N" > "$OUT/shard_$i.log" 2>&1; then
          echo "shard $i/$N done $(date +%T)"
        else
          echo "shard $i/$N FAILED ($OUT/shard_$i.log)" >&2
          exit 1
        fi
      ) &
      pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
      wait "$pid" || failed=1
    done
    exit "$failed" ;;
  *) echo "STAGE must be prep, build or finish"; exit 2 ;;
esac
echo "$STAGE done $(date +%T)"
