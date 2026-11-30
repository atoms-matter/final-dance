#!/bin/bash
# The teammate's current best g20_tiltsel (Nadir current-best-1123) with the abstention layer's logging arm, on dev2 (exact + truth
# hidden 3 km) and d1raw (exact + truth hidden 1 km), DEM on (tags g20*) and DEM off (tags g20nd*). One job, one account slot.
#   cd /scratch/yashm.iitp/full_v/repo_g20_abst && sbatch --reservation=iitp -w rpgpu009 --gres=gpu:2 --cpus-per-task=48 tools/param/g20_log.sbatch
#SBATCH -J ideaforge_abst_g20_log
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 04:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -o pipefail
B=/scratch/yashm.iitp/full_v
export REPO=$B/repo_g20_abst
export GTIFF_MAX_CUMULATED_MEM_USAGE=200000000      # as the teammate's runs: the 8 GiB default breaks DEM reads on compute nodes
cd $REPO || exit 2
for t in g20_dev2 g20_dev2_masked3k g20 g20_masked g20nd_dev2 g20nd_dev2_masked3k g20nd g20nd_masked; do [ -e $B/eval/results/$t ] && { echo "STOP: $t exists"; exit 2; }; done
for t in check_switch check_final_rules check_corroborate check_position; do PYTHONPATH=$REPO /scratch/yashm.iitp/envs/nadir/bin/python tests/$t.py || { echo "STOP: $t failed"; exit 2; }; done
source tools/param/mps_once.sh
X="NGPU=2 K=6 OMP=4 MODES=exact"
echo "== dev2 $(date +%T)";        env $X ARM=g20_log_dev2 TAG=g20_dev2 SETS=dev2 bash tools/param/full_v_eval.sbatch || echo "g20_dev2 FAILED"
echo "== d1raw $(date +%T)";       env $X ARM=g20_log_d1 TAG=g20 SETS=d1raw bash tools/param/full_v_eval.sbatch || echo "g20 FAILED"
echo "== dev2 masked $(date +%T)"; env $X ARM=g20_log_dev2 TAG=g20_dev2_masked3k MASK=3000 SETS=dev2 bash tools/param/full_v_eval.sbatch || echo "g20_dev2_masked3k FAILED"
echo "== d1 masked $(date +%T)";   env $X ARM=g20_log_d1 TAG=g20_masked MASK=1000 SETS=d1raw bash tools/param/full_v_eval.sbatch || echo "g20_masked FAILED"
echo "== DEM off: dev2 $(date +%T)";        env $X ARM=g20_nodem_log_dev2 TAG=g20nd_dev2 SETS=dev2 bash tools/param/full_v_eval.sbatch || echo "g20nd_dev2 FAILED"
echo "== DEM off: d1raw $(date +%T)";       env $X ARM=g20_nodem_log_d1 TAG=g20nd SETS=d1raw bash tools/param/full_v_eval.sbatch || echo "g20nd FAILED"
echo "== DEM off: dev2 masked $(date +%T)"; env $X ARM=g20_nodem_log_dev2 TAG=g20nd_dev2_masked3k MASK=3000 SETS=dev2 bash tools/param/full_v_eval.sbatch || echo "g20nd_dev2_masked3k FAILED"
echo "== DEM off: d1 masked $(date +%T)";   env $X ARM=g20_nodem_log_d1 TAG=g20nd_masked MASK=1000 SETS=d1raw bash tools/param/full_v_eval.sbatch || echo "g20nd_masked FAILED"
echo "== done $(date +%T)"
