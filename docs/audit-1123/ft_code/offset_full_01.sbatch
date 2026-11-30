#!/bin/bash
# stage 0.3: truth-to-map shift of every flight segment (hif_offset.py), CPU only
#SBATCH -J ideaforge_stage0_offset
#SBATCH -p cpu
#SBATCH -A nsmext
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH -t 04:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 GDAL_CACHEMAX=256 GTIFF_MAX_CUMULATED_MEM_USAGE=4000000000 OFF_PROCS=46 HIF_FT=$W/ft_run2/ PYTHONUNBUFFERED=1
cd $W; echo start $(date)
/scratch/yashm.iitp/envs/nadir/bin/python ft_code/hif_offset.py stage0/offset_full_01.jsonl 100000 $(cat stage0/src_part_01 | tr "\n" " ") 2>&1 | grep -v Warn
echo end $(date)
