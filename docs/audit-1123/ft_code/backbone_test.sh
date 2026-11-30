#!/bin/bash
# Stage 6 backbone test (16 Nov): frozen feature extractors vs the ResNet / s250 brute force, on the stage-0 dev pair set (3,000 pairs), one
# process per matcher (EfficientLoFTR and MINIMA both name their package `src`). Run on one GPU (CUDA_VISIBLE_DEVICES set by the caller).
#   SMOKE=1: 20 pairs per matcher.  Output: stage6/cmp_<name>.json, then stage2_report.py stage6 s250bf
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=$W/stage0/ HIF_VAL_SITES= PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps:$CODE/stubs MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export CMP_PAIRS=$W/stage0/dev_pairs.pkl CMP_OUT=$W/stage6/cmp_ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $W/stage6; [ -n "$SMOKE" ] && export CMP_SHARD=0/150 CMP_OUT=$W/stage6/smoke_
S250=$B/weights/minima_loftr_ft_s250.ckpt
SPECS=${SPECS:-"s250bf=bf:$S250 s250bb=bb:$S250 stockbb=bb:stock dinob9=dino:dinov2_vitb14:8:1.0 dinob=dino:dinov2_vitb14:-1:1.0 dinobup=dino:dinov2_vitb14:-1:1.75 dinol=dino:dinov2_vitl14:-1:1.0 dinolup=dino:dinov2_vitl14:-1:1.75 dtlora=dinotok:lora:1:1.0 dtloraup=dinotok:lora:1:1.75 dtstock=dinotok:stock:1:1.0 aliked=aliked:2048 eloftr=eloftr:0.2 eloftr05=eloftr:0.05"}
for s in $SPECS; do echo "== $s $(date +%T)"; $PY $CODE/hif_cmp.py run $s 2>&1 | grep -v Warning | tail -3; done
[ -z "$SMOKE" ] && $PY $CODE/stage2_report.py $W/stage6 s250bf 2>&1 | head -40
echo "backbone test done $(date +%T)"
