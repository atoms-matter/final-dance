#!/bin/bash
# pair5, last step on its slot: pair-level brute-force scores of the two new training runs at every checkpoint (GPU = this slot's, set by pair2's side())
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; NP=/scratch/yashm.iitp/nadir-param; REPO=$W/repo_bench
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps:$W/ft_code/stubs MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export CMP_PAIRS=$W/stage0/dev_pairs.pkl CMP_OUT=$W/stage6/cmp_ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for st in 500 1000 1500 2000 2500; do
  c=$W/stage5/runs/lr5e5_noad/minima_loftr_ft_s$st.ckpt; [ -f $c ] && /scratch/yashm.iitp/envs/nadir/bin/python $W/ft_code/hif_cmp.py run "nad$st=bf:$c" 2>&1 | tail -1
  c=$W/stage5/runs/swap_resnet_fw1/minima_loftr_ft_s$st.ckpt; [ -f $c ] && /scratch/yashm.iitp/envs/nadir/bin/python $W/ft_code/hif_cmp.py run "swfw$st=swap:$c:resnet" 2>&1 | tail -1
done
/scratch/yashm.iitp/envs/nadir/bin/python $W/ft_code/stage2_report.py $W/stage6 s250bf 2>&1 | grep homog | grep -E "^(s250bf|swres|nad|swfw)"
echo CKPT_SCORES_DONE
