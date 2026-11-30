#!/bin/bash
# training-batch smoke (17 Nov): numeric check of SDPA vs LoFTR FullAttention, 20-step runs of the three new options, checkpoint checks, reload + score 10 pairs.
# $1 GPU, $2 pair job (MPS)
export CUDA_VISIBLE_DEVICES=$1 CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$2/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$2/log
W=/scratch/yashm.iitp/hif_fine_v1; B=/scratch/yashm.iitp/full_v; NP=/scratch/yashm.iitp/nadir-param; REPO=$W/repo_bench; PY=/scratch/yashm.iitp/envs/nadir/bin/python
S250=$B/weights/minima_loftr_ft_s250.ckpt; cd $W
echo "== numeric check"
PYTHONPATH=$W/ft_code:$NP/models/MINIMA/third_party/LoFTR_minima $PY - <<P
import torch, arch_mods as AM
from src.loftr.loftr_module.linear_attention import FullAttention
q,k,v=(torch.randn(2,50,8,32,device="cuda") for _ in range(3)); km=torch.ones(2,50,dtype=torch.bool,device="cuda"); km[1,40:]=False; qm=torch.ones(2,50,dtype=torch.bool,device="cuda")
a=FullAttention()(q,k,v,qm,km); b=AM.SDPAAttention()(q,k,v,qm,km); print("SDPA vs FullAttention max abs diff %.2e" % (a-b).abs().max().item())
P
I="--init $S250 --tuav-val 0 --lr 5e-5 --sched cosine --warmup 5 --seed 0"
for spec in "smk_attn|--coarse-attn full" "smk_lora|--lora 16" "smk_frz|--swap resnet --swap-lr-mult 20 --freeze-coarse"; do
  n=${spec%%|*}; x=${spec#*|}; rm -rf stage5/runs/$n
  export RUN=$n STEPS=20 VE=10 BS=4 WK=4 ARGS="$I $x"; bash ft_code/ft5.sbatch 2>&1 | grep -E "trainable|batch size|VAL step 20|TRAIN|Error|Traceback" | head -6
done
echo "== checkpoint checks"
PYTHONPATH=$W/ft_code $PY - <<P
import torch
L=lambda p: torch.load(p,map_location="cpu",weights_only=False)["state_dict"]
s=L("$S250"); s={k[8:] if k.startswith("matcher.") else k:v for k,v in s.items()}
for run in ("smk_attn","smk_lora","smk_frz"):
    a=L("stage5/runs/%s/minima_loftr_ft_s0.ckpt"%run); b=L("stage5/runs/%s/minima_loftr_ft_s20.ckpt"%run)
    ck=[k for k in a if k.startswith("loftr_coarse")]
    d0=max((a[k].float()-s[k].float()).abs().max().item() for k in ck if k in s); d20=max((b[k].float()-a[k].float()).abs().max().item() for k in ck)
    extra=[k for k in b if "lora" in k]; ad=[k for k in b if "adapter" in k]
    print(run, "coarse keys", len(ck), "| step0 vs s250 max diff %.2e" % d0, "| step20 vs step0 coarse max change %.2e" % d20, "| lora keys left", len(extra), "| adapter keys", len(ad))
P
echo "== reload + score 10 pairs"
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps:$W/ft_code/stubs MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
export CMP_PAIRS=$W/stage0/dev_pairs.pkl CMP_OUT=$W/stage6/smoke_ CMP_SHARD=0/300
NADIR_COARSE_ATTN=full $PY ft_code/hif_cmp.py run "smkattn=bf:$W/stage5/runs/smk_attn/minima_loftr_ft_s20.ckpt" 2>&1 | grep -E "COARSE_ATTN|done|ms per|Error" | head -3
$PY ft_code/hif_cmp.py run "smklora=bf:$W/stage5/runs/smk_lora/minima_loftr_ft_s20.ckpt" 2>&1 | grep -E "done|ms per|Error|Missing|Unexpected" | head -3
$PY ft_code/hif_cmp.py run "smkfrz=swap:$W/stage5/runs/smk_frz/minima_loftr_ft_s20.ckpt:resnet" 2>&1 | grep -E "swap load|done|ms per|Error" | head -3
echo SMOKE_BATCH_DONE
