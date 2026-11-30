#!/bin/bash
# hif_fine_v1 round 3 (hif_exp3.py): depth ablation of the coarse transformer and a verification head, on given checkpoints. One GPU. usage: SPECS="name=ckpt ..." sbatch exp3.sbatch
#SBATCH -J ideaforge_hif_geo
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=${HIF_FT:-$W/ft_run2/} HIF_VAL_SITES=${HIF_VAL_SITES-TheewatersBox23ZA,OorlogskloofBox15ZA}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent PYTHONDONTWRITEBYTECODE=1
echo "start $(date) host $(hostname)"
$PY $CODE/hif_geo.py $SPECS 2>&1 | grep -v Warning | tee $HIF_FT/geo.txt
echo "done $(date)"
