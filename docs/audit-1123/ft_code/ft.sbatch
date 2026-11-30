#!/bin/bash
# hif_fine_v1 fine-matcher run: (1) a label for every usable frame, (2) fixed validation pairs, (3) six training runs, three per GPU, (4) the table. See RULE.txt.
#SBATCH -J ideaforge_hif_ft
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 06:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
set -o pipefail
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=${HIF_FT:-$W/ft_run1/}; mkdir -p $HIF_FT/refine $HIF_FT/runs
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export LABELS=/scratch/yashm.iitp/thermal_uav/ftlow/labels_fused.csv
S250=$B/weights/minima_loftr_ft_s250.ckpt
STEPS=${STEPS:-1500}; VE=${VE:-250}; KR=${KR:-11}; BUDGET=${BUDGET:-25}; WK=${WK:-7}; NG=${NG:-2}
echo "start $(date) host $(hostname) FT $HIF_FT"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"; sleep 30; done ) > $HIF_FT/gpu.log 2>&1 &
SAMP=$!
echo "== 1 labels $(date +%T)"
if [ ! -f $HIF_FT/labels.csv ]; then
  K=$((NG * KR))
  for j in $(seq 0 $((K - 1))); do
    CUDA_VISIBLE_DEVICES=$((j % NG)) $PY $CODE/hif_refine.py frames $j $K $HIF_FT/refine/frames.$j.jsonl > $HIF_FT/refine/frames.$j.log 2>&1 &
  done
  wait $(jobs -p | grep -v "^$SAMP$")
  $PY $CODE/hif_refine.py labels 2>&1 | tee $HIF_FT/labels.txt
fi
[ -f $HIF_FT/labels.csv ] || { echo "no labels.csv: stopping"; kill $SAMP; exit 1; }
echo "== 2 validation pairs $(date +%T)"
[ -f $HIF_FT/val_test.pkl ] || HIF_PROCS=40 $PY $CODE/hif_refine.py val val test
$PY $CODE/hif_refine.py sheet 8
[ -f $HIF_FT/val_val.pkl ] || { echo "no val pairs: stopping"; kill $SAMP; exit 1; }
echo "== 3 training $(date +%T)"
run() {  # name gpu args...
  n=$1; g=$2; shift 2
  [ -f $HIF_FT/runs/$n/done ] && return
  ( CUDA_VISIBLE_DEVICES=$g $PY $CODE/train_hif.py --out $HIF_FT/runs/$n --steps $STEPS --val-every $VE --budget-gb $BUDGET --workers $WK "$@" > $HIF_FT/runs/$n.log 2>&1 && touch $HIF_FT/runs/$n/done || echo "[run $n] FAILED" ) &
}
mkdir -p $HIF_FT/runs
if [ -n "$SMOKE" ]; then
  run smoke 0 --init stock --p-tuav 0.4
else
  run A_stock_hif   0 --init stock
  run B_stock_mix   0 --init stock --p-tuav 0.4
  run E_stock_mix_s1 0 --init stock --p-tuav 0.4 --seed 1
  run C_s250_hif    1 --init $S250
  run D_s250_mix    1 --init $S250 --p-tuav 0.4
  run F_stock_mix_fine 1 --init stock --p-tuav 0.4 --fine
fi
wait $(jobs -p | grep -v "^$SAMP$")
echo "== 4 report $(date +%T)"
$PY $CODE/report.py $HIF_FT | tee $HIF_FT/report.txt
tail -3 $HIF_FT/gpu.log; kill $SAMP
echo "done $(date)"
