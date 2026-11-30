#!/bin/bash
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
export HIF_FT=$W/ft_run2/ HIF_VAL_SITES=TheewatersBox23ZA,OorlogskloofBox15ZA PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=${GPU:-1}
cd $W; /scratch/yashm.iitp/envs/nadir/bin/python $CODE/${SCRIPT:-hif_corr.py} "$@" 2>&1 | grep -v Warning
