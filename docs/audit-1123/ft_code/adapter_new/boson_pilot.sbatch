#!/bin/bash
# adapter_new step 1a pilot (22 Nov): 300 boson train frames, CFOG as built and with yaw + 180 (convention check). CPU only.
#SBATCH -J ideaforge_bos_pilot
#SBATCH -p gpu -A nsmext --gres=gpu:1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH -t 00:45:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/adapter_new_1122/%x_%j.out
cd /scratch/yashm.iitp/hif_fine_v1/adapter_new_1122
export GTIFF_MAX_CUMULATED_MEM_USAGE=2000000000 OMP_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 PROCS=46 PYTHONUNBUFFERED=1
P=/scratch/yashm.iitp/envs/nadir/bin/python; S=/scratch/yashm.iitp/hif_fine_v1/ft_code/adapter_new/boson_cfog.py
FLIP=0 $P $S pilot_asis.jsonl 300 && FLIP=1 $P $S pilot_flip.jsonl 300 && echo PILOT_OK
