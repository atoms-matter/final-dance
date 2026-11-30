#!/bin/bash
# minutes left in the current Slurm job (prints a large number outside a job). 17 Nov: guard so no work is still running at the time limit
# (a job killed at its limit while blocked in /scratch I/O drains the node with "Kill task failed").
[ -z "$SLURM_JOB_ID" ] && { echo 99999; exit 0; }
L=$(squeue -h -j $SLURM_JOB_ID -o %L 2>/dev/null)
[ -z "$L" ] && { echo 99999; exit 0; }
d=0; [[ $L == *-* ]] && { d=${L%%-*}; L=${L#*-}; }
IFS=: read -ra p <<< "$L"
case ${#p[@]} in 3) h=${p[0]}; m=${p[1]};; 2) h=0; m=${p[0]};; *) h=0; m=0;; esac
echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m ))
