#!/bin/bash
# hif_fine_v1 oracle test: the fine stage alone, given ONE crop at the truth (offset 0) or beside it (offset 700 m, an impostor), loose thresholds, every candidate logged.
# CONFIGS="tag:arm:extra_env ..." run one after another on this job GPU (bench.sbatch body, NG=1). usage: CONFIGS=... sbatch oracle.sbatch
#SBATCH -J ideaforge_hif_oracle
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH -t 06:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
H="20140703t172752_CanyonLands 20150204t194631_ControlledRelease 20150427t171046_MeteorCrater 20150428t191950_ControlledRelease 20190501t210017_YoloCA 20231109t121336_AgulhasBox5ZA 20231109t121532_AgulhasBox5ZA"
for c in $CONFIGS; do
  IFS=: read -r tag arm ex <<< "$c"
  for off in ${OFFS:-0 700}; do
    [ -n "$FRESH" ] && [ -z "$OSETS" ] && rm -rf /scratch/yashm.iitp/full_v/eval/results/hif_or_${tag}_o$off
    echo "== $tag offset $off $(date +%T)"
    env NG=1 K=${K:-16} N=${N:-32} MODES=exact SETS="${OSETS:-hif_d1truth $H tuav_test}" ARM=$arm TAG=hif_or_${tag}_o$off NADIR_ORACLE_OFF_M=$off $(echo $ex | tr "," " ") bash /scratch/yashm.iitp/hif_fine_v1/ft_code/bench.sbatch 2>&1 | grep -E "FAILED|STOP|^\| (hif_d1|held|seen|tuav|d1 prior)" | cut -c1-140
  done
done
echo "all done $(date +%T)"
