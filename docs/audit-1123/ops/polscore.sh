#!/bin/bash
# polarity screen (s6_scr_inv + continuation s6_scr_invc): both looks vs normal by replay (pol_combo.py), 1,600-frame screening subset
cd /scratch/yashm.iitp/hif_fine_v1/ft_code; P=/scratch/yashm.iitp/envs/nadir/bin/python
echo "coverage: $($P covered.py s6_scr_inv,s6_scr_invc ../stage5/screen_subset_x2.txt)"
$P pol_combo.py s6_scr_inv,s6_scr_invc 2>&1 | tail -16
echo POLSCORE_DONE
