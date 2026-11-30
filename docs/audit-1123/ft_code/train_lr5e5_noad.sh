#!/bin/bash
export CUDA_VISIBLE_DEVICES=0 CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_809208/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_809208/log
cd /scratch/yashm.iitp/hif_fine_v1
export RUN=lr5e5_noad STEPS=2500 VE=500 BS=12 WK=6 ARGS="--init /scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt --tuav-val 0 --lr 5e-5 --sched cosine --warmup 200 --accum 4 --seed 0"; bash ft_code/ft5.sbatch
