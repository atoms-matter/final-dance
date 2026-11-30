#!/bin/bash
# Wrong-height test of the final pipeline: g20_tiltsel logging arm (DEM on, as shipped) on dev2 / d1raw with every row's alt x 0.8 and x 1.25
# (tools/param/make_wh_sets.py; scored at the true height, alt_true). Exact + truth hidden, as g20_log.sbatch. Then replay offline:
#   python eval/v4_replay.py RESULTS --tag g20wh_dev2 --metadata-root SETS --arms ag_v5_ivw4     (and --tag g20wh)
# Pass: the layer adds no wrong answer and no truth-hidden false answer over the gate at either multiplier.
#   cd /scratch/yashm.iitp/full_v/repo_g20_abst && python tools/param/make_wh_sets.py ../eval/sets dev2 d1raw && \
#   sbatch --reservation=iitp --gres=gpu:2 --cpus-per-task=48 tools/param/g20_wh.sbatch
#SBATCH -J ideaforge_abst_g20_wh
#SBATCH -p gpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH -t 05:00:00
#SBATCH -o /scratch/yashm.iitp/full_v/logs/%x_%j.out
set -o pipefail
B=/scratch/yashm.iitp/full_v
export REPO=$B/repo_g20_abst
export GTIFF_MAX_CUMULATED_MEM_USAGE=200000000
cd $REPO || exit 2
for t in g20wh_dev2 g20wh_dev2_masked3k g20wh g20wh_masked; do [ -e $B/eval/results/$t ] && { echo "STOP: $t exists"; exit 2; }; done
for s in dev2_h080 dev2_h125 d1raw_h080 d1raw_h125; do [ -f $B/eval/sets/$s/metadata.csv ] || { echo "STOP: run make_wh_sets.py first ($s)"; exit 2; }; done
grep -q alt_true tools/run_local.py || { echo "STOP: run_local.py does not score at alt_true"; exit 2; }
source tools/param/mps_once.sh
X="NGPU=2 K=6 OMP=4 MODES=exact"
echo "== dev2 $(date +%T)";        env $X ARM=g20_log_dev2 TAG=g20wh_dev2 SETS="dev2_h080 dev2_h125" bash tools/param/full_v_eval.sbatch || echo "g20wh_dev2 FAILED"
echo "== d1raw $(date +%T)";       env $X ARM=g20_log_d1 TAG=g20wh SETS="d1raw_h080 d1raw_h125" bash tools/param/full_v_eval.sbatch || echo "g20wh FAILED"
echo "== dev2 masked $(date +%T)"; env $X ARM=g20_log_dev2 TAG=g20wh_dev2_masked3k MASK=3000 SETS="dev2_h080 dev2_h125" bash tools/param/full_v_eval.sbatch || echo "g20wh_dev2_masked3k FAILED"
echo "== d1 masked $(date +%T)";   env $X ARM=g20_log_d1 TAG=g20wh_masked MASK=1000 SETS="d1raw_h080 d1raw_h125" bash tools/param/full_v_eval.sbatch || echo "g20wh_masked FAILED"
echo "== done $(date +%T)"
