#!/bin/bash
# train_new.sh RUN INIT SEED (22 Nov adapter_new): cstk's / cs250's exact recipe + boson_real as its own source (25 % of draws, no sensor aug), then pair scores of every checkpoint.
cd /scratch/yashm.iitp/hif_fine_v1
export RUN=$1 STEPS=2500 VE=500 BS=12 WK=20 ARGS="--init $2 --tuav-val 0 --lr 5e-5 --sched cosine --warmup 200 --accum 6 --seed $3 --swap resnet --swap-lr-mult 20 --freeze-coarse --p-tuav 0.5 --p-boson 0.25"
export HIF_BOSON_ROWS=/scratch/yashm.iitp/hif_fine_v1/adapter_new_1122/boson_rows.csv HIF_SENSOR_AUG_BOSON=0,0
bash ft_code/ft5_clean.sbatch > logs/$1.out 2>&1; tail -2 logs/$1.out
B=/scratch/yashm.iitp/full_v; NP=/scratch/yashm.iitp/nadir-param; REPO=/scratch/yashm.iitp/hif_fine_v1/repo_bench; PY=/scratch/yashm.iitp/envs/nadir/bin/python
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps:/scratch/yashm.iitp/hif_fine_v1/ft_code/stubs MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 CMP_PAIRS=/scratch/yashm.iitp/hif_fine_v1/stage0/dev_pairs.pkl CMP_OUT=/scratch/yashm.iitp/hif_fine_v1/stage6_new/cmp_ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /scratch/yashm.iitp/hif_fine_v1/stage6_new
for st in 500 1000 1500 2000 2500; do c=/scratch/yashm.iitp/hif_fine_v1/stage5/runs/$1/minima_loftr_ft_s$st.ckpt; [ -f $c ] && $PY /scratch/yashm.iitp/hif_fine_v1/ft_code/hif_cmp.py run "$1$st=swap:$c:resnet" 2>&1 | grep -v -i warn | tail -1; done
echo NEW_TRAIN_DONE $1
