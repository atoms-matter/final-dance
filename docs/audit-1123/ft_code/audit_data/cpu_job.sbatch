#!/bin/bash
# audit 23 Nov: CPU analysis step on a GPU-partition node (cpu queue ~2 days). export SCRIPT=... ARGS=... before sbatch.
#SBATCH -J ideaforge_s_audit
#SBATCH -p gpu -A nsmext --gres=gpu:1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH -t 02:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/audit_data_1123/%x_%j.out
cd /scratch/yashm.iitp/hif_fine_v1
export GTIFF_MAX_CUMULATED_MEM_USAGE=2000000000 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 PROCS=46 PYTHONUNBUFFERED=1
/scratch/yashm.iitp/envs/nadir/bin/python $SCRIPT $ARGS && echo AUDIT_STEP_OK
