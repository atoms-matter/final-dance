#!/bin/bash
# pair-queue CMD helper (17 Nov): one CPU-bound bench2 run AND one GPU-bound training arm side by side on this slot's GPU, so the GPU stays busy
# while the pipeline workers wait on CPU. CMD context: CUDA_VISIBLE_DEVICES = the slot's single GPU, MPS env inherited from the pair job.
# par_line.sh TAG ARM ENV(comma) SETS ONLY_FILE K TRAIN_RUN "TRAIN_ARGS"
tag=$1; arm=$2; ex=$3; sets=$4; only=$5; k=$6; run=$7; targs=$8
cd /scratch/yashm.iitp/hif_fine_v1
left=$(bash ft_code/time_left.sh)   # 17 Nov guard: nothing may still run at the time limit (a kill during /scratch I/O drains the node)
tp=""
if [ "$left" -ge 115 ]; then bash ft_code/train_arm_side.sh x x $run "$targs" > logs/$run.out 2>&1 & tp=$!
else echo "par_line: SKIP training $run: only $left min left"; fi
echo "par_line: $tag (K=$k) + training $run ($(date +%T))"
[ "$left" -lt 40 ] && echo "par_line: SKIP $tag: only $left min left" || env GPU_BASE=0 NG=1 K=$k SETS="$sets" ONLY=$only ARM=$arm TAG=hif_p_$tag $(echo $ex | tr "," " ") bash ft_code/bench2.sbatch 2>&1 | grep -E "FAILED|STOP|Traceback" | cut -c1-200
echo "par_line: $tag done $(date +%T); waiting for $run"
[ -n "$tp" ] && wait $tp; echo "par_line: $run done $(date +%T)"
