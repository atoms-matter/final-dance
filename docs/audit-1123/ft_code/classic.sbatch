#!/bin/bash
# hif_fine_v1: model-free registration test (hif_classic.py), CPU only.
#SBATCH -J ideaforge_hif_classic
#SBATCH -p cpu,gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH -t 02:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=${HIF_FT:-$W/ft_run2/} HIF_VAL_SITES=TheewatersBox23ZA,OorlogskloofBox15ZA HIF_PROCS=${HIF_PROCS:-46}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=8589934592
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps PYTHONDONTWRITEBYTECODE=1
echo "start $(date) host $(hostname)"
$PY $CODE/hif_classic.py ${N:-1500} ${KINDS:-good} ${SPLITS:-train,val} 2>&1 | grep -v Warning
echo "done $(date)"
