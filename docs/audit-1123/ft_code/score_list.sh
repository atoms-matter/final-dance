#!/bin/bash
# score swap checkpoints on the dev pair set by brute force. $1 GPU, $2 pair job id (MPS), then items name=run:step:kind
export CUDA_VISIBLE_DEVICES=$1 CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$2/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$2/log; shift 2
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; NP=/scratch/yashm.iitp/nadir-param; REPO=$W/repo_bench
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps:$W/ft_code/stubs MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export CMP_PAIRS=$W/stage0/dev_pairs.pkl CMP_OUT=$W/stage6/cmp_ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for it in "$@"; do n=${it%%=*}; r=${it#*=}; run=${r%%:*}; rest=${r#*:}; st=${rest%%:*}; k=${rest#*:}
  /scratch/yashm.iitp/envs/nadir/bin/python $W/ft_code/hif_cmp.py run "$n=swap:$W/stage5/runs/$run/minima_loftr_ft_s$st.ckpt:$k" 2>&1 | grep -v -i warn | tail -1
done
/scratch/yashm.iitp/envs/nadir/bin/python $W/ft_code/stage2_report.py $W/stage6 s250bf 2>&1 | grep homog | grep -E "^(s250bf|sw)"
echo SCORE_DONE
