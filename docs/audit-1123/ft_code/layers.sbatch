#!/bin/bash
# hif_fine_v1: one training run on one GPU. usage: NAME=... ARGS="..." HIF_FT=... sbatch train1.sbatch
#SBATCH -J ideaforge_hif_layers
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH -t 02:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=${HIF_FT:-$W/ft_run5/} HIF_VAL_SITES=${HIF_VAL_SITES-TheewatersBox23ZA,OorlogskloofBox15ZA} HIF_ROMA_W=${HIF_ROMA_W:-2.0}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export LABELS=/scratch/yashm.iitp/thermal_uav/ftlow/labels_fused.csv PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "start $(date) host $(hostname)"; $PY $CODE/hif_layers.py $SPECS 2>&1 | grep -v Warning | tee $HIF_FT/layers.txt; echo "done $(date)"
