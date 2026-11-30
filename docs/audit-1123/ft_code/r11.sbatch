#!/bin/bash
# round 11 wave: up to 2 training runs (one per GPU) + pair-level inference variants (hif_r11.py) sharing GPU 0. RUNS="name|args;name|args" EVAL="name=ckpt ..." EVAL_AFTER="1": evaluate the trained runs' last checkpoints too
#SBATCH -J ideaforge_hif_r11
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 03:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=${HIF_FT:-$W/ft_run2/} HIF_VAL_SITES=${HIF_VAL_SITES-TheewatersBox23ZA,OorlogskloofBox15ZA} HIF_ROMA_W=${HIF_ROMA_W:-2.0}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export LABELS=/scratch/yashm.iitp/thermal_uav/ftlow/labels_fused.csv PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $HIF_FT/runs; echo "start $(date) host $(hostname)"
( while true; do nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' '; echo " $(date +%T)"; sleep 60; done ) > $W/logs/r11_gpu_$SLURM_JOB_ID.log 2>&1 &
MON=$!
g=0; PIDS=""; DONE_CK=""
IFS=';' read -ra RR <<< "$RUNS"
for spec in "${RR[@]}"; do
  IFS='|' read -r n args renv <<< "$spec"; n=$(echo $n); [ -z "$n" ] && continue
  ( env $(echo $renv | tr "," " ") CUDA_VISIBLE_DEVICES=$g $PY $CODE/train_hif.py --out $HIF_FT/runs/$n --steps ${STEPS:-1000} --val-every ${VE:-250} --bs ${BS:-12} --workers ${WK:-18} $args > $HIF_FT/runs/$n.log 2>&1 < /dev/null && touch $HIF_FT/runs/$n/done || echo "[run $n] FAILED" ) &
  PIDS="$PIDS $!"; g=$((g + 1)); DONE_CK="$DONE_CK $n"
done
[ -n "$EVAL" ] && CUDA_VISIBLE_DEVICES=${EVAL_GPU:-0} $PY $CODE/hif_r11.py $EVAL 2>&1 | grep -v Warning
[ -n "$PIDS" ] && wait $PIDS
if [ -n "$EVAL_AFTER" ]; then
  E0=""; E1=""; k=0
  for n in $DONE_CK; do for s in ${EVAL_STEPS:-500 1000}; do c=$HIF_FT/runs/$n/minima_loftr_ft_s$s.ckpt; [ -f $c ] || continue
    if [ $((k % 2)) -eq 0 ]; then E0="$E0 ${n}_s$s=$c"; else E1="$E1 ${n}_s$s=$c"; fi; k=$((k + 1)); done; done
  [ -n "$E0" ] && ( CUDA_VISIBLE_DEVICES=0 $PY $CODE/${EVAL_SCRIPT:-hif_r11.py} $E0 2>&1 | grep -v Warning ) &
  [ -n "$E1" ] && ( CUDA_VISIBLE_DEVICES=1 $PY $CODE/${EVAL_SCRIPT:-hif_r11.py} $E1 2>&1 | grep -v Warning ) &
  wait $(jobs -p | grep -v "^$MON$")
fi
kill $MON
$PY $CODE/r11_report.py $HIF_FT ${REPORT_PREFIX:-r11_} | tee $HIF_FT/r11_report_$SLURM_JOB_ID.txt
echo "done $(date)"
