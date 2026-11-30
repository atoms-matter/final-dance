#!/bin/bash
# pair-level polarity test: s250 brute force on the inverted query, and both polarities (more inliers kept). $1 GPU, $2 pair job (MPS)
export CUDA_VISIBLE_DEVICES=$1 CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$2/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$2/log
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; NP=/scratch/yashm.iitp/nadir-param; REPO=$W/repo_bench
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps:$W/ft_code/stubs MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export CMP_PAIRS=$W/stage0/dev_pairs.pkl CMP_OUT=$W/stage6/cmp_ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S250=$B/weights/minima_loftr_ft_s250.ckpt
for s in "s250inv=bfinv:$S250" "s250pol=bfpol:$S250"; do /scratch/yashm.iitp/envs/nadir/bin/python $W/ft_code/hif_cmp.py run "$s" 2>&1 | grep -v -i warn | tail -1; done
/scratch/yashm.iitp/envs/nadir/bin/python $W/ft_code/stage2_report.py $W/stage6 s250bf 2>&1 | grep -E "^(s250bf|s250inv|s250pol) .*homog|band|^ +[0-9]|^(s250bf|s250inv|s250pol) " | head -30
echo POL_DONE
