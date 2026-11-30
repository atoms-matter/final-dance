#!/bin/bash
# E2 screen decision (CPU replay): ARM tags vs the true-bf control (exh4_tbf_*) on the frames both cover; bars fold-tuned (SC grid 0.8-2.0).
# usage: screen_e2.sh NAME TAG1,TAG2,...   Rule (PLAN_V4 E2, fixed): primary >= +0.005 and no group (city1 / P4 / HyTES) < -0.005.
cd /scratch/yashm.iitp/hif_fine_v1/ft_code; P=/scratch/yashm.iitp/envs/nadir/bin/python
bash merge_tags.sh $(echo $2 | tr , " ")
C=exh4_tbf_0,exh4_tbf_1,exh4_tbf_2,exh4_tbf_0k,exh4_tbf_2k,exh4_tbf_0c,exh4_tbf_1c,exh4_tbf_2c
export PER_F=1 SC=0.8,0.9,1.0,1.15,1.3,1.5,1.75,2.0 POOLS= CANVAS=fit
echo "### $1 (FIT) vs true-bf control (CUR)"
$P e1_bundle.py $C $2 2>&1 | grep -E "frames in|baseline|^fit |fixed f|Traceback|Error" | head -14
echo "SCREEN_DONE $1"
