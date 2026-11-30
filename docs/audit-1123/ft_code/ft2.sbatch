#!/bin/bash
# hif_fine_v1 round 2: (1) MINIMA-RoMa labels the frames stock LoFTR could not match, (2) labels + validation pairs (half good, half RoMa-labelled; two high-altitude sites moved
# from train to val), (3) training runs, ONE per GPU (a step needs 24 to 70 GB depending on its pairs), in waves. Runs are listed in $HIF_FT/runs.txt: name | args.
#SBATCH -J ideaforge_hif_ft2
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 08:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
set -o pipefail
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=${HIF_FT:-$W/ft_run2/}; SRC=${SRC:-$W/ft_run1}; mkdir -p $HIF_FT/roma $HIF_FT/runs
export HIF_VAL_SITES=${HIF_VAL_SITES-TheewatersBox23ZA,OorlogskloofBox15ZA} HIF_ROMA_W=${HIF_ROMA_W:-2.0}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export LABELS=/scratch/yashm.iitp/thermal_uav/ftlow/labels_fused.csv PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=$NP/models/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NADIR_THIRD_PARTY=$NP/models/third_party NADIR_DINOV2_LOCAL=$NP/models/torch_hub_parent/hub/facebookresearch_dinov2_main
STEPS=${STEPS:-1500}; VE=${VE:-250}; KR=${KR:-9}; WK=${WK:-20}; BS=${BS:-12}
echo "start $(date) host $(hostname) FT $HIF_FT"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"; sleep 30; done ) > $HIF_FT/gpu.log 2>&1 &
SAMP=$!
others() { jobs -p | grep -v "^$SAMP$"; }
echo "== 1 roma labels $(date +%T)"
if [ ! -f $HIF_FT/labels.csv ]; then
  cp $SRC/pan_limits.json $HIF_FT/pan_limits.json
  K=$((2 * KR))
  for j in $(seq 0 $((K - 1))); do
    CUDA_VISIBLE_DEVICES=$((j % 2)) HIF_FT=$SRC/ HIF_VAL_SITES= $PY $CODE/hif_roma.py frames $j $K $HIF_FT/roma/frames.$j.jsonl > $HIF_FT/roma/frames.$j.log 2>&1 &
  done
  wait $(others)
  grep -h "Traceback\|Error" $HIF_FT/roma/frames.*.log | sort | uniq -c | sort -rn | head -5
  $PY $CODE/hif_roma.py labels $SRC 2>&1 | tee $HIF_FT/labels.txt
fi
[ -f $HIF_FT/labels.csv ] || { echo "no labels.csv: stopping"; kill $SAMP; exit 1; }
echo "== 2 validation pairs $(date +%T)"
[ -f $HIF_FT/val_test.pkl ] || $PY $CODE/hif_roma.py val
[ -f $HIF_FT/val_val.pkl ] || { echo "no val pairs: stopping"; kill $SAMP; exit 1; }
echo "== 3 training $(date +%T)"
g=0
while IFS='|' read -r n args; do
  n=$(echo $n); [ -z "$n" ] && continue
  if [ ! -f $HIF_FT/runs/$n/done ]; then
    ( CUDA_VISIBLE_DEVICES=$g $PY $CODE/train_hif.py --out $HIF_FT/runs/$n --steps $STEPS --val-every $VE --bs $BS --workers $WK $args > $HIF_FT/runs/$n.log 2>&1 < /dev/null && touch $HIF_FT/runs/$n/done || echo "[run $n] FAILED" ) &
    g=$((g + 1))
    if [ $g -eq 2 ]; then wait $(others); g=0; echo "wave done $(date +%T)"; $PY $CODE/report.py $HIF_FT | tail -30; fi
  fi
done < $HIF_FT/runs.txt
wait $(others)
echo "== 4 report $(date +%T)"
$PY $CODE/report.py $HIF_FT | tee $HIF_FT/report.txt
tail -2 $HIF_FT/gpu.log; kill $SAMP
echo "done $(date)"
