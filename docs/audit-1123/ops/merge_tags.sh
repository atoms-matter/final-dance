#!/bin/bash
# merge_tags.sh TAG ...: write <set>_exact.jsonl from parts/ for every set that has parts but no merged file (as bench2's final step). 21 Nov.
R=/scratch/yashm.iitp/full_v/eval/results
for t in "$@"; do d=$R/hif_p_$t; [ -d $d/parts ] || continue
  for f in $d/parts/*_exact.*.jsonl; do [ -e "$f" ] || continue; s=$(basename $f); s=${s%_exact.*.jsonl}; [ -f $d/${s}_exact.jsonl ] || cat $d/parts/${s}_exact.*.jsonl > $d/${s}_exact.jsonl; done
  echo "$t merged frames $(cat $d/*_exact.jsonl 2>/dev/null | wc -l)"
done
