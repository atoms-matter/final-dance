#!/bin/bash
# 3-frame check of repo_v3 before looks.sbatch / remeasure.sbatch (run-1 follow-up, part A). Network blocked for the whole job (A2).
# (1) masked: 3 d1raw frames, --mask-truth-m 1000: no Q1 spot or fine candidate within 1 km of the truth (A1).
# (2) coarse_only on 3 BrazoriaTX frames: every ranker list in the log (C3). (3) wrong metadata + shadow arms on 3 d1raw frames:
# `seconds` = debug.t_total, without the shadow arms (A4). Then tools/param/check3.py prints PASS / FAIL per item.
#SBATCH -J ideaforge_fullv_check3
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 00:45:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -eo pipefail
B=/scratch/yashm.iitp/full_v
export REPO=${REPO:-$B/repo_v3}
PY=/scratch/yashm.iitp/envs/nadir/bin/python
export HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 http_proxy=http://127.0.0.1:9   # A2: no network
cd $REPO
source tools/param/mps_once.sh
TAG=check3_masked MASK=1000 N=3 MODES=exact SETS=d1raw K=1 bash tools/param/full_v_eval.sbatch
TAG=check3_coarse ARM=coarse_only N=3 MODES=exact SETS=20231012t161514_BrazoriaTX K=1 bash tools/param/full_v_eval.sbatch
TAG=check3_tune ARM=tune N=3 MODES=wrong SETS=d1raw K=1 bash tools/param/full_v_eval.sbatch
$PY tools/param/check3.py $B/eval
