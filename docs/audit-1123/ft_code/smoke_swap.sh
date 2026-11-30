#!/bin/bash
# smoke: 20 steps of the dino swap arm (bs 4), then hif_cmp swap on 10 dev pairs. Runs on GPU $1 of the node.
export CUDA_VISIBLE_DEVICES=$1 CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_809004/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_809004/log
cd /scratch/yashm.iitp/hif_fine_v1
export RUN=smoke_swap_dino STEPS=20 VE=10 BS=4 WK=4 ARGS="--init /scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt --swap dino --tuav-val 0 --lr 5e-5 --sched cosine --warmup 5"
bash ft_code/ft5.sbatch 2>&1 | tail -15
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; NP=/scratch/yashm.iitp/nadir-param; REPO=$W/repo_bench
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps:$W/ft_code/stubs MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export CMP_PAIRS=$W/stage0/dev_pairs.pkl CMP_OUT=$W/stage6/smoke_ CMP_SHARD=0/150
/scratch/yashm.iitp/envs/nadir/bin/python $W/ft_code/hif_cmp.py run "swapdino=swap:$W/stage5/runs/smoke_swap_dino/minima_loftr_ft_s20.ckpt:dino" 2>&1 | grep -v Warning | tail -5
echo SMOKE_DONE
