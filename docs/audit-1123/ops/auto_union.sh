#!/bin/bash
# wait until every "TAGS=ONLY_FILE" group is fully covered (original + continuation tags), then run the analysis command in ft_code.
# auto_union.sh "CMD" "tagA,tagAc=file" ["tagB,tagBc=file" ...]
O=$(dirname "$0"); cmd=$1; shift
for g in "$@"; do t=${g%%=*}; f=${g#*=}
  until [ "$($O/s.sh "/scratch/yashm.iitp/envs/nadir/bin/python /scratch/yashm.iitp/hif_fine_v1/ft_code/covered.py $t $f" </dev/null 2>/dev/null)" = yes ]; do sleep 240; done
  echo "$t covered $(date +%T)"
done
$O/s.sh "cd /scratch/yashm.iitp/hif_fine_v1/ft_code; $cmd" </dev/null 2>&1 | grep -v -i warn | tail -30
