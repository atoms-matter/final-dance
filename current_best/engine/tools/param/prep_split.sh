#!/bin/bash
# Split map preprocessing on PARAM: prep (1 job, no heavy GPU use) -> NODES build jobs at once (PER_NODE shards each) -> finish (CPU).
#   MAP=<map file or folder> OUT=<preprocess folder> CFG=<config json> NODES=2 PER_NODE=6 bash tools/param/prep_split.sh
# BANK=auto (default) builds the BoQ / MegaLoc bank only if CFG sets no_desc false; pass BANK=off for the current pipeline (its arm sets no_desc).
# Resumable: resubmit the same command after a failure, finished units are skipped.
set -eo pipefail
: ${MAP:?} ${OUT:?} ${CFG:?}
NODES=${NODES:-2}; PER_NODE=${PER_NODE:-6}
cd "$(dirname "$0")/../.."
E="ALL,MAP=$MAP,OUT=$OUT,CFG=$CFG,NODES=$NODES,PER_NODE=$PER_NODE,BANK=${BANK:-auto},REPO=$PWD"
S="sbatch --parsable --reservation=${RES:-iitp}"
p=$($S --gres=gpu:1 --cpus-per-task=8 -t ${PREP_T:-12:00:00} --export=$E,STAGE=prep tools/param/prep_split.sbatch)
b=$($S --gres=gpu:2 --cpus-per-task=48 -t ${BUILD_T:-24:00:00} --array=0-$((NODES - 1)) --dependency=afterok:$p --export=$E,STAGE=build tools/param/prep_split.sbatch)
f=$($S --gres=gpu:1 --cpus-per-task=8 -t ${FINISH_T:-06:00:00} --dependency=afterok:$b --export=$E,STAGE=finish tools/param/prep_split.sbatch)
echo "prep $p -> build $b (array 0-$((NODES - 1)), $((NODES * PER_NODE)) shards) -> finish $f"
