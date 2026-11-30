#!/bin/bash
# one arm of the stage-6 trained backbone test on GPU $1 of this node: KIND $2 (resnet | dino). Identical recipe for both arms.
export CUDA_VISIBLE_DEVICES=$1 CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_809004/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_809004/log
cd /scratch/yashm.iitp/hif_fine_v1
export RUN=swap_$2_b STEPS=2500 VE=500 BS=12 WK=6 ARGS="--init /scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt --swap $2 --tuav-val 0 --lr 5e-5 --swap-lr-mult 20 --sched cosine --warmup 200 --accum 4 --seed 0"
bash ft_code/ft5.sbatch
