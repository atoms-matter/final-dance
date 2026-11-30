#!/bin/bash
# build + pair-level score uniform checkpoint soups (17 Nov). $1 GPU
export CUDA_VISIBLE_DEVICES=$1
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; NP=/scratch/yashm.iitp/nadir-param; REPO=$W/repo_bench; PY=/scratch/yashm.iitp/envs/nadir/bin/python; R=$W/stage5/runs; S=$W/stage5/soups
$PY $W/ft_code/soup_ckpts.py $S/soup_nad_all.ckpt $R/lr5e5_noad/minima_loftr_ft_s{500,1000,1500,2000,2500}.ckpt
$PY $W/ft_code/soup_ckpts.py $S/soup_swresb_all.ckpt $R/swap_resnet_b/minima_loftr_ft_s{500,1000,1500}.ckpt
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps:$W/ft_code/stubs MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export CMP_PAIRS=$W/stage0/dev_pairs.pkl CMP_OUT=$W/stage6/cmp_ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY $W/ft_code/hif_cmp.py run "soupnad=bf:$S/soup_nad_all.ckpt" 2>&1 | grep -v -i warn | tail -1
$PY $W/ft_code/hif_cmp.py run "soupswres=swap:$S/soup_swresb_all.ckpt:resnet" 2>&1 | grep -v -i warn | tail -1
$PY $W/ft_code/stage2_report.py $W/stage6 s250bf 2>&1 | grep homog | grep -E "^(s250bf|soupnad|soupswres|swresb500|nad500)"
echo SOUPS_DONE
