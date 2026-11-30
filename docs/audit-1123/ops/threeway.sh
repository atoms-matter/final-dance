#!/bin/bash
# E0a (21 Nov): three-way matcher-path comparison by replay (CPU), on the frames all three runs cover.
#  as-run mix (exh3_fit: canvas fit, 85 % of tuav calls through MINIMA's wrapper) vs TRUE bf at the fit canvas (exh4_tbf_*, NADIR_FIT_DIRECT=1)
#  bf at a 640 x 480 crop (exh_s250bf_A/B/C) vs TRUE bf fit
# Rule (fixed 17 Nov): higher fold-tuned primary wins; a tie (CI spans 0) goes to true bf. city1 / P4 / HyTES read separately.
cd /scratch/yashm.iitp/hif_fine_v1/ft_code; P=/scratch/yashm.iitp/envs/nadir/bin/python
T=exh4_tbf_0,exh4_tbf_1,exh4_tbf_2,exh4_tbf_0k,exh4_tbf_2k,exh4_tbf_0c,exh4_tbf_1c,exh4_tbf_2c
for p in 0 1 2; do echo "coverage part $p: $($P covered.py $T ../stage5/dev3_p$p.txt)"; done
export PER_F=1 SC=0.8,0.9,1.0,1.15,1.3,1.5,1.75,2.0 POOLS= CANVAS=fit
echo "### as-run mix (exh3_fit) = CUR  vs  TRUE bf fit = FIT"
$P e1_bundle.py exh3_fit_0,exh3_fit_1,exh3_fit_2 $T 2>&1 | grep -E "frames in|baseline|^fit |fixed f|Traceback|Error" | head -14
echo "### bf crop 640x480 (exh_s250bf) = CUR  vs  TRUE bf fit = FIT"
$P e1_bundle.py exh_s250bf_A,exh_s250bf_B,exh_s250bf_C $T 2>&1 | grep -E "frames in|baseline|^fit |fixed f|Traceback|Error" | head -14
echo THREEWAY_DONE
