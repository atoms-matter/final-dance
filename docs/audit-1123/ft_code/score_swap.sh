#!/bin/bash
# score swap checkpoints of step $2 (both arms) on the dev pair set by brute force, on GPU $1 of this node (pair job $3's MPS)
export CUDA_VISIBLE_DEVICES=$1 CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$3/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$3/log
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; NP=/scratch/yashm.iitp/nadir-param; REPO=$W/repo_bench
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps:$W/ft_code/stubs MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export CMP_PAIRS=$W/stage0/dev_pairs.pkl CMP_OUT=$W/stage6/cmp_ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for k in resnet dino; do
  /scratch/yashm.iitp/envs/nadir/bin/python $W/ft_code/hif_cmp.py run "sw${k}$2=swap:$W/stage5/runs/swap_$k/minima_loftr_ft_s$2.ckpt:$k" 2>&1 | grep -v -i warn | tail -2
done
/scratch/yashm.iitp/envs/nadir/bin/python $W/ft_code/stage2_report.py $W/stage6 s250bf 2>&1 | grep -E "^(s250bf|s250bb|swresnet|swdino)" | grep homog
echo SCORE_DONE $2
