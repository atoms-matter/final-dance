#!/bin/bash
# full-pipeline benchmark of several configurations, one after another, on this 2-GPU job. CONFIGS="tag:arm:env,env ..."  (bench.sbatch body)
#SBATCH -J ideaforge_hif_pipe
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 06:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
H="20140703t172752_CanyonLands 20150204t194631_ControlledRelease 20150427t171046_MeteorCrater 20150428t191950_ControlledRelease 20190501t210017_YoloCA 20231109t121336_AgulhasBox5ZA 20231109t121532_AgulhasBox5ZA"
for c in $CONFIGS; do
  IFS=: read -r tag arm ex <<< "$c"
  echo "== $tag $(date +%T)"
  env NG=${PNG:-2} K=${K:-12} SETS="${PSETS:-hif_d1truth d1raw $H tuav_test}" ARM=$arm TAG=hif_p_$tag $(echo $ex | tr "," " ") bash /scratch/yashm.iitp/hif_fine_v1/ft_code/bench2.sbatch 2>&1 | grep -E "FAILED|STOP|Traceback" | cut -c1-200
  echo "-- $tag done $(date +%T)"; cat /scratch/yashm.iitp/full_v/eval/results/hif_p_$tag/SUMMARY.md 2>/dev/null | grep "^|" | cut -c1-150
done
echo "all done $(date +%T)"
