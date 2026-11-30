#!/bin/bash
# bench2 = bench.sbatch with a per-worker set order (Stage 3 GPU-utilisation fix). full_v on the eval table. Phase 1: preprocess every map (resumable; maps spread over both GPUs, PRE_PAR at a time per GPU).
# Phase 2: K pipeline workers per GPU; worker j runs frame shard j of every set (run_local.py --prior-sc --keys), parts merged per set.
# Submit from yashm; files under /scratch/yashm.iitp/full_v. Smoke: N=3 SETS="a b" sbatch -t 00:45:00 -J ideaforge_fullv_smoke ...
#SBATCH -J ideaforge_hif_bench
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 04:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -eo pipefail
B=/scratch/yashm.iitp/full_v
export REPO=${REPO:-/scratch/yashm.iitp/hif_fine_v1/repo_bench}; export NADIR_FIT_POS=${FIT_POS:-} HIF_ALLOW_CKPT=1
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export TORCH_HOME=$B/weights/torch PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 GDAL_CACHEMAX=512
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps     # pydeps: kornia 0.6.11, as in the laptop checks
ARM=${ARM:-}; MASK=${MASK:-}     # MASK=1000: truth-masked impostor run (run_local.py --mask-truth-m)
#     # optional overlay tools/param/arms/<ARM>.json (base_parts.sbatch, tune.sbatch)
GPU_BASE=${GPU_BASE:-0}; read -ra GPUS <<< "$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} | tr , " ")"     # the physical GPU ids Slurm gave this job (devices are not fenced per job on this cluster); GPU_BASE: first slot used (pair2.sbatch)
NG=${NG:-2}; K=${K:-8}; PRE_PAR=${PRE_PAR:-3}; N=${N:-1000000}; MODES=${MODES:-exact}; TAG=${TAG:-run}
ONLY=${ONLY:-}; WRONG_ARGS=${WRONG_ARGS:-}     # WRONG_ARGS: what MODES=wrong passes to run_local.py (default --wrong = 10 deg, 10 %; e.g. "--err 5 0.3")
SETS=${SETS:-$([ -n "$ONLY" ] && cut -d' ' -f1 $ONLY | sort -u || ls $B/eval/sets)}
MIN_FREE_GB=${MIN_FREE_GB:-40}
if [[ "${SLURM_JOB_NAME:-}" == ideaforge_s_pair* ]]; then left=$(bash /scratch/yashm.iitp/hif_fine_v1/ft_code/time_left.sh)   # 17 Nov guard (pair jobs only)
  [ "$left" -lt 40 ] && { echo "STOP: $TAG not started, only $left min left in the job"; exit 0; }; fi
R=$B/eval/results/$TAG; mkdir -p $R/parts $R/keys
cd $REPO

quota_ok() {   # Lustre charges files to their owner: this job's writes count against $USER (the submitting account, now yashm), whatever the folder
  local s=$(lfs quota -u $USER /scratch | awk 'NR==3{print int(($4-$2)/1048576)}')     # kbytes -> GB
  echo "free quota: $USER ${s} GB"; [ "$s" -ge "$MIN_FREE_GB" ]
}
quota_ok || { echo "STOP: under $MIN_FREE_GB GB quota left"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# MPS: the K workers on a GPU run their kernels side by side instead of taking turns (without it, 100 % "utilisation" can still leave SMs idle)
# MPS_OUTER=1: the calling job (looks / base_parts / tune .sbatch) started MPS once for all its runs; leave it alone here.
if [ "${MPS_OUTER:-0}" = 1 ]; then echo "MPS from outer job (${CUDA_MPS_PIPE_DIRECTORY:-off})"
else
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$SLURM_JOB_ID/log
  mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
  if [ "${MPS:-1}" = 1 ] && nvidia-cuda-mps-control -d; then echo "MPS on"; else echo "MPS off"; unset CUDA_MPS_PIPE_DIRECTORY; fi
  trap 'echo quit | nvidia-cuda-mps-control 2>/dev/null || true' EXIT
fi
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ') ram_used_gb $(free -g | awk 'NR==2{print $3}') cpu_idle $(top -b -n1 | awk '/^%Cpu/{print $8}') frames $(cat $R/parts/*.jsonl 2>/dev/null | wc -l)"; sleep 60; done ) > $R/usage.log 2>&1 &
mon=$!

# phase 1: preprocess the maps the chosen sets need
MAPS=$(for s in $SETS; do $PY -c "import json;print(json.load(open('$B/eval/sets/$s/set.json'))['map'])"; done | sort -u)
pre() {   # $1 gpu, $2 map
  local cfg=$B/eval/maps/$2/config.json
  [ -f $B/eval/maps/$2/pre/manifest.json ] && return 0
  echo "[gpu$1] preprocess $2 $(date +%T)"
  CUDA_VISIBLE_DEVICES=$1 $PY -m nadirx.preprocess --map "$($PY -c "import json;print(json.load(open('$cfg'))['map'])")" --out $B/eval/maps/$2/pre \
    --config $cfg > $B/logs/pre_$2.log 2>&1 && echo "[gpu$1] preprocess $2 done $(date +%T)" || echo "[gpu$1] FAILED preprocess $2"
}
i=0
for m in $MAPS; do
  pre ${GPUS[$(( GPU_BASE + i % NG ))]} $m & i=$((i + 1))
  while [ $(jobs -rp | wc -l) -ge $((2 * PRE_PAR + 1)) ]; do sleep 5; done     # +1: the usage monitor
done
while [ $(jobs -rp | wc -l) -gt 1 ]; do sleep 5; done
quota_ok || { echo "STOP after preprocess: under $MIN_FREE_GB GB quota left"; kill $mon; exit 3; }

# phase 2: W = 2K workers, worker j on GPU j % 2, shard j of every set
W=$((NG * K))
for s in $SETS; do
  [ -f $B/eval/maps/$($PY -c "import json;print(json.load(open('$B/eval/sets/$s/set.json'))['map'])")/pre/manifest.json ] || { echo "skip $s: map not built"; continue; }
  if [ -n "$ONLY" ]; then awk -v s=$s '$1 == s {print $2}' $ONLY      # ONLY=<file of "set filename" lines>: rerun just those frames
  else tail -n +2 $B/eval/sets/$s/metadata.csv | cut -d, -f1; fi | awk -v W=$W -v d=$R/keys/$s '{print > (d "." (NR - 1) % W)}'
done
worker() {   # $1 = worker index
  local j=$1 gpu=${GPUS[$(( GPU_BASE + $1 % NG ))]}
  mkdir -p /tmp/fullv_${TAG}_$j
  local order=$(echo $SETS | tr " " "\n" | awk -v j=$j 'NF{a[n++]=$0} END{for(i=0;i<n;i++) print a[(i+j)%n]}')   # bench2: worker j starts at set j (mod n): workers are not all on the same (CPU-heavy) set at once
  for s in $order; do
    local sd=$B/eval/sets/$s cfg=$B/eval/maps/$($PY -c "import json;print(json.load(open('$B/eval/sets/$s/set.json'))['map'])")/config.json
    [ -f $R/keys/$s.$j ] || continue
    for mode in $MODES; do
      local o=$R/parts/${s}_${mode}.$j.jsonl
      CUDA_VISIBLE_DEVICES=$gpu TMPDIR=/tmp/fullv_${TAG}_$j $PY tools/run_local.py --config $cfg --metadata $sd/metadata.csv --images $sd/images \
        --keys $R/keys/$s.$j --out $o --prior-sc --budget ${BUDGET:-27} --n $N $([ $mode = wrong ] && echo ${WRONG_ARGS:---wrong}) ${ARM:+--arm $REPO/tools/param/arms/$ARM.json} ${MASK:+--mask-truth-m $MASK} > ${o%.jsonl}.log 2>&1 \
        || echo "[w$j] FAILED $s $mode (${o%.jsonl}.log)"
    done
  done
  echo "[w$j] done $(date +%T)"
}
echo "phase 2: $W workers ($K per GPU) $(date +%T)"
for j in $(seq 0 $((W - 1))); do worker $j & done
while [ $(jobs -rp | wc -l) -gt 1 ]; do sleep 10; done
kill $mon
for s in $SETS; do for mode in $MODES; do
  ls $R/parts/${s}_${mode}.*.jsonl >/dev/null 2>&1 && cat $R/parts/${s}_${mode}.*.jsonl > $R/${s}_${mode}.jsonl
done; done
$PY tools/eval_summary.py $B/eval $TAG | tee $R/SUMMARY.md
grep -h "FAILED\|Traceback\|Error" $R/parts/*.log | sort | uniq -c | sort -rn | head -20 || true
quota_ok || true
