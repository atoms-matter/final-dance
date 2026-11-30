#!/bin/bash
# regime_batch.sh LIST NPAR: run every line of LIST ("SET ARM LEVEL IMG DEMV TAG") with regime_retry.sh, NPAR at a time, on the caller's GPU.
cat $1 | xargs -P ${2:-3} -L 1 bash /scratch/yashm.iitp/hif_fine_v1/ft_code/audit_data/regime_retry.sh
