#!/bin/bash
# One logging worker: claims tasks from $ROOT/tasks.tsv by mkdir (so any number of workers on any number of nodes share the queue) and runs
# run_local.py on each: the full_v pipeline with the abstention hook on, one record per frame in $ROOT/logs/<task>/rec.jsonl.
#   worker.sh GPU WID        env: ROOT (default abst), BUDGET (default 90 s: long enough that the clock almost never cuts a chain)
B=/scratch/yashm.iitp/full_v; ROOT=${ROOT:-$B/abst}; REPO=${REPO:-$B/repo_abst}; BUDGET=${BUDGET:-90}
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export TORCH_HOME=$B/weights/torch PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 GDAL_CACHEMAX=512
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps
export CUDA_VISIBLE_DEVICES=$1 TMPDIR=/tmp/abst_${SLURM_JOB_ID:-0}_$2
mkdir -p "$TMPDIR" "$ROOT"/{claimed,done,failed}; cd "$REPO" || exit 1
# a worker whose GPU does not work must not touch the queue: it would fail and mark every task it claims (found 10 Nov: MPS device numbering)
cuda_ok() { $PY -c "import torch; torch.zeros(1).cuda()" > /dev/null 2>&1; }
cuda_ok || { echo "$(date +%T) w$2: CUDA not usable on gpu $1 (CVD=$CUDA_VISIBLE_DEVICES, MPS=${CUDA_MPS_PIPE_DIRECTORY:-off}); worker exits, queue untouched"; exit 3; }
while IFS=$'\t' read -r name set mode keys flags; do
  mkdir "$ROOT/claimed/$name" 2>/dev/null || continue
  map=$($PY -c "import json;print(json.load(open('$B/eval/sets/$set/set.json'))['map'])")
  cfg=$B/eval/maps/$map/config.json; sd=$B/eval/sets/$set; L=$ROOT/logs/$name; mkdir -p "$L"
  for try in 1 2; do
    : > "$L/rec.jsonl"
    $PY tools/run_local.py --config "$cfg" --metadata "$sd/metadata.csv" --images "$sd/images" --keys "$keys" --out "$L/run.jsonl" \
        --abstain-log "$L/rec.jsonl" --budget "$BUDGET" $flags > "$L/run.log" 2>&1 && { touch "$ROOT/done/$name"; break; }
    echo "$(date +%T) w$2 $name failed (try $try), see $L/run.log"
  done
  if [ ! -f "$ROOT/done/$name" ]; then
    # failed twice: a real failure only if the GPU still works; otherwise give the task back and stop this worker
    if cuda_ok; then mkdir "$ROOT/failed/$name" 2>/dev/null; else rmdir "$ROOT/claimed/$name"; echo "$(date +%T) w$2: CUDA lost on gpu $1, $name given back"; exit 3; fi
  fi
done < "$ROOT/tasks.tsv"
echo "$(date +%T) w$2 on gpu $1: queue empty"
