#!/bin/bash
# stage 5: ONE training run on ONE GPU (train_hif.py), stage-0 v2 labels by default. RUN=name ARGS="..." (export in the shell, then sbatch: --export splits on commas)
#SBATCH -J ideaforge_s5_train
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH -t 08:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=$W/stage0/ HIF_VAL_SITES=
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export LABELS=/scratch/yashm.iitp/thermal_uav/ftlow/labels_fused.csv PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=$W/stage5/runs/$RUN; mkdir -p $O
echo "start $(date) host $(hostname) RUN $RUN ARGS $ARGS"
$PY $CODE/train_hif.py --out $O --labels v2 --val none --steps ${STEPS:-2000} --val-every ${VE:-500} --bs ${BS:-12} --workers ${WK:-20} $ARGS 2>&1 | grep -v Warning
[ ${PIPESTATUS[0]} = 0 ] && touch $O/done && echo "TRAIN OK $(date)" || echo "TRAIN FAILED $(date)"
