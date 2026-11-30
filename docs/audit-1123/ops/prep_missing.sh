#!/bin/bash
# morning pair job (pair4), first step on both sides: one ONLY file per unfinished run = frames assigned but never written (missing_keys.py);
# a run that never started gets its full frame list (W3 / L2: their subset file; dev / impostor runs: every frame of the 16 dev sets).
cd /scratch/yashm.iitp/hif_fine_v1; P=/scratch/yashm.iitp/envs/nadir/bin/python; R=/scratch/yashm.iitp/full_v/eval/results; S5=stage5
PS="20140703t172752_CanyonLands_tc 20150427t171046_MeteorCrater_tc 20190501t210017_YoloCA_tc 20231109t121336_AgulhasBox5ZA_tc 20231109t121532_AgulhasBox5ZA_tc 20150204t194631_ControlledRelease 20150428t191950_ControlledRelease hif_SwartbergBox7ZA_tc mt_train_old_20140703172752_s0 mt_train_old_20150427171046_s0 mt_train_old_20230622114838_s0 mt_train_old_20231109121336_s0 mt_train_20210526t225210_ImperialCA_s0 mt_train_20210824t104744_KirunaSE_s0 tuav_val P4_val300"
full() { for s in $PS; do tail -n +2 /scratch/yashm.iitp/full_v/eval/sets/$s/metadata.csv | cut -d, -f1 | sed "s/^/$s /"; done; }
for t in imp_best105 s3_mask_rest1 dev_best105_abst imp_best105_abst_b w3_g075 s5_scr_L2ema10k; do
  o=$S5/miss_$t.txt
  if [ -d $R/hif_p_$t/keys ] && [ -n "$(ls $R/hif_p_$t/keys)" ]; then $P ft_code/missing_keys.py $t $o
  else case $t in w3_g075) cp $S5/w3_hialt.txt $o;; s5_scr_L2ema10k) cp $S5/screen_subset_x2.txt $o;; s3_mask_rest1) : > $o;; *) full > $o;; esac; fi
  echo "$t -> $(grep -c . $o) frames"
done
