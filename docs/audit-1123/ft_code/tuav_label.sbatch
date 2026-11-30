#!/bin/bash
# Thermal-UAV model-free labels on CPU only: MODE=validate (the 505 fused-label frames, then tuav_label_check.py) or MODE=all (every eligible
# train-split frame). sbatch -p standard -c 48 --export=ALL,MODE=validate ft_code/tuav_label.sbatch
#SBATCH -J ideaforge_tuavlab
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH -t 02:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
PY=/scratch/yashm.iitp/envs/nadir/bin/python; W=/scratch/yashm.iitp/hif_fine_v1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd $W; echo "start $(date +%T) host $(hostname) MODE $MODE"
$PY ft_code/tuav_cfog_label.py $MODE stage5/tuav/cfog_$MODE.csv 0/1 46 2>&1 | grep -v Warn | tail -5
[ "$MODE" = validate ] && $PY ft_code/tuav_label_check.py stage5/tuav/cfog_validate.csv
echo "end $(date +%T)"
