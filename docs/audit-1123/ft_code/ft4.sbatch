#!/bin/bash
# hif_fine_v1 round 4: mine the impostors a checkpoint finds hardest (hif_mine.py), then training runs that replay them, ONE per GPU. Runs: $HIF_FT/runs4.txt (name | args).
#SBATCH -J ideaforge_hif_ft4
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 04:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=${HIF_FT:-$W/ft_run2/}
export HIF_VAL_SITES=${HIF_VAL_SITES-TheewatersBox23ZA,OorlogskloofBox15ZA} HIF_ROMA_W=${HIF_ROMA_W:-2.0}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export LABELS=/scratch/yashm.iitp/thermal_uav/ftlow/labels_fused.csv PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STEPS=${STEPS:-1250}; VE=${VE:-250}; WK=${WK:-20}; BS=${BS:-12}
MINE_CKPT=${MINE_CKPT:-$HIF_FT/runs/G_stock_roma/minima_loftr_ft_s1000.ckpt}
echo "start $(date) host $(hostname) FT $HIF_FT"
echo "== 1 mining $(date +%T)"
[ -f $HIF_FT/hardneg.json ] || CUDA_VISIBLE_DEVICES=0 $PY $CODE/hif_mine.py $MINE_CKPT ${NMINE:-10000} ${KEEP:-0.15} 2>&1 | grep -v Warning | tee $HIF_FT/mine.txt
[ -f $HIF_FT/hardneg.json ] || { echo "no hardneg.json: stopping"; exit 1; }
export HIF_HARDNEG=$HIF_FT/hardneg.json
echo "== 2 training $(date +%T)"
g=0; PIDS=""
while IFS='|' read -r n args; do
  n=$(echo $n); [ -z "$n" ] && continue
  [ -f $HIF_FT/runs/$n/done ] && continue
  ( CUDA_VISIBLE_DEVICES=$g $PY $CODE/train_hif.py --out $HIF_FT/runs/$n --steps $STEPS --val-every $VE --bs $BS --workers $WK $args > $HIF_FT/runs/$n.log 2>&1 < /dev/null && touch $HIF_FT/runs/$n/done || echo "[run $n] FAILED" ) &
  PIDS="$PIDS $!"; g=$((g + 1))
  if [ $g -eq 2 ]; then wait $PIDS; g=0; PIDS=""; echo "wave done $(date +%T)"; fi
done < $HIF_FT/runs4.txt
[ -n "$PIDS" ] && wait $PIDS
echo "== 3 report $(date +%T)"
$PY $CODE/report.py $HIF_FT | tee $HIF_FT/report4.txt
echo "done $(date)"
