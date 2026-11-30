#!/bin/bash
# one training-batch arm (17 Nov) on GPU $1 inside pair job $2 (srun --overlap): RUN $3, extra args $4. Same recipe for every arm:
# s250 init, lr 5e-5, cosine (warmup 200) over 2,500 steps, batch 12 (accumulation 6 -> 2 per micro-batch, low memory), seed 0, ckpt every 500.
export CUDA_VISIBLE_DEVICES=$1 CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$2/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$2/log
cd /scratch/yashm.iitp/hif_fine_v1
export RUN=$3 STEPS=2500 VE=500 BS=12 WK=6 ARGS="--init /scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt --tuav-val 0 --lr 5e-5 --sched cosine --warmup 200 --accum 6 --seed 0 $4"
bash ft_code/ft5.sbatch
