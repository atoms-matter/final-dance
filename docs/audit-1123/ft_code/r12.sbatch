#!/bin/bash
# round 12 pair-level tests (hif_r12.py), two GPUs in parallel: SPEC0 on GPU 0, SPEC1 on GPU 1
#SBATCH -J ideaforge_hif_r12
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=24
#SBATCH --gres=gpu:2
#SBATCH -t 02:00:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
W=/scratch/yashm.iitp/hif_fine_v1; CODE=$W/ft_code; B=/scratch/yashm.iitp/full_v; REPO=$B/repo_v4; NP=/scratch/yashm.iitp/nadir-param
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HIF_FT=$W/ft_run2/ HIF_VAL_SITES=TheewatersBox23ZA,OorlogskloofBox15ZA PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export PYTHONPATH=$REPO:$REPO/fine_bs:$REPO/fine_bs/scripts:$B/pydeps MINIMA_REPO=$NP/models/MINIMA TORCH_HOME=$NP/models/torch_hub_parent FT_TRUST_CHECKPOINTS=1 PYTHONDONTWRITEBYTECODE=1
echo "start $(date)"
CUDA_VISIBLE_DEVICES=0 $PY $CODE/hif_r12.py $SPEC0 2>&1 | grep -v Warning &
CUDA_VISIBLE_DEVICES=1 $PY $CODE/hif_r12.py $SPEC1 2>&1 | grep -v Warning &
wait
$PY $CODE/r11_report.py $HIF_FT r12_ | tee $HIF_FT/r12_report.txt
echo "done $(date)"
