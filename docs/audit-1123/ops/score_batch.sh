#!/bin/bash
# training batch (17 Nov): pair-level brute-force scores of every batch arm + control at every checkpoint on the dev pair set; already-scored
# names are skipped. GPU = the caller's CUDA_VISIBLE_DEVICES (pair job side) unless $1 is given.
[ -n "$1" ] && export CUDA_VISIBLE_DEVICES=$1
left=$(bash /scratch/yashm.iitp/hif_fine_v1/ft_code/time_left.sh); [ "$left" -lt 25 ] && { echo "score_batch: SKIP, only $left min left"; exit 0; }
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; NP=/scratch/yashm.iitp/nadir-param; REPO=$W/repo_bench; PY=/scratch/yashm.iitp/envs/nadir/bin/python
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps:$W/ft_code/stubs MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export CMP_PAIRS=$W/stage0/dev_pairs.pkl CMP_OUT=$W/stage6/cmp_ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# name prefix | run dir | kind | env
for spec in "nad|lr5e5_noad|bf|" "nads1|lr5e5_noad_s1|bf|" "swres1|swap_resnet_s1|swap|" "blora|b_lora16|bf|" "battn|b_attn|bf|NADIR_COARSE_ATTN=full" "badfrz|b_adfrz|swap|" "badfw|b_adfw1|swap|" "swresb|swap_resnet_b|swap|"; do
  IFS='|' read -r pre run kind env <<< "$spec"
  for st in 500 1000 1500 2000 2500; do
    c=$W/stage5/runs/$run/minima_loftr_ft_s$st.ckpt; n=$pre$st
    [ -f $c ] || continue; [ -f $W/stage6/cmp_$n.json ] && continue
    sp="bf:$c"; [ $kind = swap ] && sp="swap:$c:resnet"
    env $env $PY $W/ft_code/hif_cmp.py run "$n=$sp" 2>&1 | grep -v -i warn | tail -1
  done
done
$PY $W/ft_code/stage2_report.py $W/stage6 s250bf 2>&1 | grep homog | grep -E "^(s250bf|nad|blora|battn|badfrz|badfw|swresb|swresnet)"
echo SCORE_BATCH_DONE
