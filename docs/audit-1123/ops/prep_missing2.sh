#!/bin/bash
# continuation helper (17 Nov): for each TAG=FULL_ONLY_FILE argument, write stage5/miss_TAG.txt = frames of FULL_ONLY_FILE that TAG has not written
# (missing_keys.py when TAG has keys; the full file when TAG never started). Run from a pair job's CMD line.
cd /scratch/yashm.iitp/hif_fine_v1; P=/scratch/yashm.iitp/envs/nadir/bin/python; R=/scratch/yashm.iitp/full_v/eval/results
for a in "$@"; do t=${a%%=*}; full=${a#*=}; o=stage5/miss_$t.txt
  if [ -d $R/hif_p_$t/keys ] && [ -n "$(ls $R/hif_p_$t/keys)" ]; then $P ft_code/missing_keys2.py $t $o; else cp $full $o; fi
  echo "$t -> $(grep -c . $o) frames to run"
done
