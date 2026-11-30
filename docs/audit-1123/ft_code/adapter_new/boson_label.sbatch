#!/bin/bash
# adapter_new step 1a (22 Nov): CFOG check of ALL boson train frames (27,532), as built; shard SH of 2 (export SH before sbatch). CPU work on a GPU-partition node (cpu queue ~2 days).
#SBATCH -J ideaforge_bos_label
#SBATCH -p gpu -A nsmext --gres=gpu:1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH -t 04:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/adapter_new_1122/%x_%j.out
cd /scratch/yashm.iitp/hif_fine_v1/adapter_new_1122
export GTIFF_MAX_CUMULATED_MEM_USAGE=2000000000 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 PROCS=46 PYTHONUNBUFFERED=1 FLIP=0
/scratch/yashm.iitp/envs/nadir/bin/python /scratch/yashm.iitp/hif_fine_v1/ft_code/adapter_new/boson_cfog.py label_all_$SH.jsonl all $SH/2 && echo LABEL_OK
