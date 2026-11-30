#!/bin/bash
# E4 (21 Nov): train MINIMA-LoFTR's fine stage only (backbone + coarse frozen) from s250 on HyTES exact labels (stage-0 verified train split), then the offline
# dev2 tilt test (e4_eval.py) on its checkpoints. Usage: e4_train_eval.sh train | eval NAME=CKPT,...   (GPU = caller)
W=/scratch/yashm.iitp/hif_fine_v1; A=/scratch/yashm.iitp/audit_1121; S250=/scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt
if [ "$1" = train ]; then
  cd $W; export RUN=e4fine STEPS=2500 VE=500 BS=12 WK=20 ARGS="--init $S250 --fine --freeze-coarse --tuav-val 0 --lr 5e-5 --sched cosine --warmup 200 --accum 6 --seed 0"
  bash ft_code/ft5.sbatch > logs/e4fine.out 2>&1; tail -2 logs/e4fine.out
  C=$W/stage5/runs/e4fine; set -- eval "e4f1000=$C/minima_loftr_ft_s1000.ckpt,e4f2500=$C/minima_loftr_ft_s2500.ckpt"
fi
cd $A/dev2; export GTIFF_MAX_CUMULATED_MEM_USAGE=200000000 PYTHONPATH=$A/engine_g1:$A/engine_g1/fine_bs:$A/engine_g1/fine_bs/scripts:$A/dev2/pydeps:/scratch/yashm.iitp/full_v/pydeps OMP_NUM_THREADS=8
export MINIMA_REPO=/scratch/yashm.iitp/nadir-param/models/MINIMA TORCH_HOME=/scratch/yashm.iitp/nadir-param/models/torch_hub_parent HIF_ALLOW_CKPT=1 FT_TRUST_CHECKPOINTS=1 E4_CKPTS=$2
tag=$(echo $2 | cut -d= -f1); /scratch/yashm.iitp/envs/nadir/bin/python e4_eval.py e4_$tag.json > e4_$tag.log 2>&1; tail -9 e4_$tag.log
echo E4_DONE $tag
