#!/bin/bash
# stage 5 canvas test: the N6 / N8 / N14 recipe (stock init, v2 labels, 40 % Thermal-UAV, layer2+3 at 0.1 x lr, 250 steps) with ONLY the training canvas
# changed (HIF_CANVAS, default 640x704), seeds 0 1 2 in a row on one GPU, then the 3-seed soup of the step-250 checkpoints (as N6814_s250).
#   export TAG=c704 HIF_CANVAS=640x704; sbatch -A nsmext ft_code/ft5c.sbatch
#SBATCH -J ideaforge_s5_canvas
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH -t 02:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=$W/stage0/ HIF_VAL_SITES= HIF_CANVAS=${HIF_CANVAS:-640x704}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export LABELS=/scratch/yashm.iitp/thermal_uav/ftlow/labels_fused.csv PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TAG=${TAG:-c704}; CK=""
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 60 > $W/logs/s5_canvas_${TAG}_gpu.log &
for SEED in 0 1 2; do
  O=$W/stage5/runs/N6c_${TAG}_seed$SEED; mkdir -p $O
  echo "start $(date) host $(hostname) canvas $HIF_CANVAS seed $SEED -> $O"
  $PY $CODE/train_hif.py --out $O --labels v2 --val none --steps 250 --val-every 250 --bs 12 --accum ${ACCUM:-2} --workers 20 \
      --init stock --p-tuav 0.4 --bb layer2,layer3,layer3_outconv --bb-lr-mult 0.1 --seed $SEED 2>&1 | grep -v Warning
  [ ${PIPESTATUS[0]} = 0 ] || { echo "TRAIN FAILED seed $SEED $(date)"; exit 1; }
  CK="$CK $O/minima_loftr_ft_s250.ckpt"
done
$PY $CODE/soup.py $W/stage5/soups/N6c_${TAG}_s250.ckpt $CK && echo "CANVAS TRAIN OK $(date)"
