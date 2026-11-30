#!/bin/bash
# submit a pair job once the job it replaces has left the queue (the account's submit limit forbids queueing it early). Retries until accepted.
# submit_after.sh WAIT_JOBID NAME SIDE_A SIDE_B
O=$(dirname "$0")
until [ -z "$($O/s.sh "squeue -h -j $1 2>/dev/null" </dev/null 2>/dev/null)" ] && $O/s.sh "sacct -j $1 -n -X -o state" </dev/null 2>/dev/null | grep -qvE "RUNNING|PENDING"; do sleep 120; done
until out=$($O/s.sh "cd /scratch/yashm.iitp/hif_fine_v1 && sbatch -A nsmext -J $2 --export=ALL,SIDE_A=$3,SIDE_B=$4 ft_code/pair2.sbatch" </dev/null 2>&1) && echo "$out" | grep -q "Submitted"; do echo "$(date +%T) $2 not accepted yet: $(echo $out | tail -c 120)"; sleep 300; done
echo "$(date +%T) $2: $out"
