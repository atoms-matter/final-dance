#!/bin/bash
# FoggyMIND (default fine mode S+L1+Qg) with the abstention layer's logging arm (dev2_log: final_rules on, no rule, so every answer is
# FoggyMIND's own) on the 9 exact sets, truth-masked d1raw (1 km), dev2 and truth-masked dev2 (3 km). Every abstention arm then replays
# offline on these logs (eval/v4_replay.py reads the shipped chain's candidates from debug.fine_s where FoggyMIND's fallback answered).
# New tags only: foggy_log, foggy_log_masked, foggy_log_dev2, foggy_log_dev2_masked3k.
#   cd /scratch/yashm.iitp/full_v/repo_foggy_abst && PARTS="dev2 dev2m" NGPU=2 sbatch -x rpgpu014,rpgpu015 --gres=gpu:2 --cpus-per-task=48 tools/param/foggy_log.sbatch
#   PARTS: any of dev2 dev2m sets d1m (default all four), so the halves can run on two nodes at once.
#SBATCH -J ideaforge_abst_foggy_log
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH -t 03:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -o pipefail
B=/scratch/yashm.iitp/full_v
export REPO=${REPO:-$B/repo_foggy_abst}
# BRUTE=1: P0's brute-force matcher (arm p0_log): LoFTR's coarse matches only, RANSAC 8 px
[ "${BRUTE:-0}" = 1 ] && export NADIR_COARSE_ONLY=1 NADIR_RANSAC_PX=8
export GTIFF_MAX_CUMULATED_MEM_USAGE=4000000000      # dev2's strip-based GeoTIFF
cd $REPO || exit 2
PARTS=${PARTS:-dev2 dev2m sets d1m}
A=${ARM_NAME:-dev2_log}; X=${PFX:-foggy_log}      # ARM_NAME / PFX: the GPU check of a chosen arm (e.g. ARM_NAME=ag_v5_swap PFX=foggy_v5swap)
declare -A TAGOF=([dev2]=${X}_dev2 [dev2m]=${X}_dev2_masked3k [sets]=$X [d1m]=${X}_masked [setsm]=${X}_masked)
for p in $PARTS; do t=${TAGOF[$p]}; [ -n "$t" ] || { echo "STOP: unknown part $p"; exit 2; }; [ -e $B/eval/results/$t ] && { echo "STOP: $t exists"; exit 2; }; done
has() { [[ " $PARTS " == *" $1 "* ]]; }
for t in check_switch check_final_rules check_corroborate; do PYTHONPATH=$REPO /scratch/yashm.iitp/envs/nadir/bin/python tests/$t.py || { echo "STOP: $t failed"; exit 2; }; done
source tools/param/mps_once.sh
SETS=${SETS_LIST:-"d1raw P4_test300 20150204t194631_ControlledRelease 20150427t171046_MeteorCrater 20150428t191950_ControlledRelease 20231012t161514_BrazoriaTX 20231109t121336_AgulhasBox5ZA 20231109t121532_AgulhasBox5ZA 20190501t210017_YoloCA"}      # SETS_LIST: other sets for parts sets / setsm (e.g. the hif_best hb_* sets)
N=${NGPU:-1}; KW=${K:-12}      # K: pipeline workers per GPU (frames in flight per GPU, under MPS)
echo "repo $REPO arm $A brute ${NADIR_COARSE_ONLY:-0} ransac ${NADIR_RANSAC_PX:-3} workers/GPU $KW"
has dev2 && { echo "== dev2 $(date +%T)"
ARM=$A TAG=${TAGOF[dev2]} MODES=exact SETS=dev2 NGPU=$N K=$KW bash tools/param/full_v_eval.sbatch || echo "${TAGOF[dev2]} FAILED"; }
has dev2m && { echo "== dev2 truth-masked $(date +%T)"
ARM=$A TAG=${TAGOF[dev2m]} MASK=3000 MODES=exact SETS=dev2 NGPU=$N K=$KW bash tools/param/full_v_eval.sbatch || echo "${TAGOF[dev2m]} FAILED"; }
has sets && { echo "== 9 exact sets $(date +%T)"
ARM=$A TAG=${TAGOF[sets]} MODES=exact SETS="$SETS" NGPU=$N K=$KW bash tools/param/full_v_eval.sbatch || echo "${TAGOF[sets]} FAILED"; }
has d1m && { echo "== d1raw truth-masked $(date +%T)"
ARM=$A TAG=${TAGOF[d1m]} MASK=1000 MODES=exact SETS=d1raw NGPU=$N K=$KW bash tools/param/full_v_eval.sbatch || echo "${TAGOF[d1m]} FAILED"; }
has setsm && { echo "== sets truth-masked $(date +%T)"
ARM=$A TAG=${TAGOF[setsm]} MASK=${MASK_SETS:-3000} MODES=exact SETS="$SETS" NGPU=$N K=$KW bash tools/param/full_v_eval.sbatch || echo "${TAGOF[setsm]} FAILED"; }
echo "== done $(date +%T)"
