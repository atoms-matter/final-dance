#!/bin/bash
# wait for a screen's tag to complete (parts == keys), then run its analysis on the login node. $1 tag, $2 command (run in ft_code)
O=$(dirname "$0")
until [ "$($O/s.sh "R=/scratch/yashm.iitp/full_v/eval/results/hif_p_$1; a=\$(cat \$R/parts/*.jsonl 2>/dev/null | wc -l); b=\$(cat \$R/keys/* 2>/dev/null | wc -l); [ \$b -gt 0 ] && [ \$a -ge \$b ] && echo yes" </dev/null 2>/dev/null)" = yes ]; do sleep 120; done
echo "$1 complete $(date +%T)"; $O/s.sh "cd /scratch/yashm.iitp/hif_fine_v1/ft_code; $2" </dev/null 2>&1 | grep -v -i warn | tail -25
