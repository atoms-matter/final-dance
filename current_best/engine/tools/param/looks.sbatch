#!/bin/bash
# Looks test (docs/handoff/full_v-looks-test.md): 3 arms x (exact on the decision sets + truth-masked impostor runs on d1raw / HN120raw).
# Arms: looks_off (shipped full_v, gate 6), looks_tail (arm A), looks_top (arm B). Results: results/looks_<arm>, results/looks_<arm>_masked.
# Then tools/looks_report.py writes results/LOOKS_REPORT.md. Submit from stanishq with the user's OK. REPO must hold this code (repo_v3).
#SBATCH -J ideaforge_fullv_looks
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 16:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -eo pipefail
B=/scratch/yashm.iitp/full_v
export REPO=${REPO:-$B/repo_v3}
PY=/scratch/yashm.iitp/envs/nadir/bin/python
SETS=${SETS:-"d1raw HN120raw P4_test300 20150204t194631_ControlledRelease 20150427t171046_MeteorCrater 20150428t191950_ControlledRelease 20231012t161514_BrazoriaTX 20231109t121336_AgulhasBox5ZA 20231109t121532_AgulhasBox5ZA 20190501t210017_YoloCA"}
MASKED=${MASKED:-"d1raw HN120raw"}
ARMS=${ARMS:-"looks_off looks_tail looks_top"}
cd $REPO
source tools/param/mps_once.sh
for a in $ARMS; do
  echo "== $a exact $(date +%T)"
  TAG=looks_$a ARM=$a MODES=exact SETS="$SETS" K=${K:-8} bash tools/param/full_v_eval.sbatch || echo "$a exact FAILED"
  echo "== $a masked $(date +%T)"
  TAG=looks_${a}_masked ARM=$a MASK=1000 MODES=exact SETS="$MASKED" K=${K:-8} bash tools/param/full_v_eval.sbatch || echo "$a masked FAILED"
done
$PY tools/looks_report.py $B/eval | tee $B/eval/results/LOOKS_REPORT.md
