#!/bin/bash
# CPU-only analyses (17 Nov; the login node times out): PRELIMINARY three-way matcher comparison and polarity screen on the frames covered so
# far (e1_bundle / pol_combo use only frames present in both logs), plus the results registry. Final numbers come from the full-coverage scorers.
#SBATCH -J ideaforge_s_cpu
#SBATCH -p standard
#SBATCH -N 1 --ntasks=1 --cpus-per-task=8
#SBATCH -t 01:30:00
#SBATCH -o /scratch/yashm.iitp/hif_fine_v1/logs/%x_%j.out
cd /scratch/yashm.iitp/hif_fine_v1/ft_code; P=/scratch/yashm.iitp/envs/nadir/bin/python
export PER_F=1 SC=0.8,0.9,1.0,1.15,1.3,1.5,1.75,2.0 POOLS= CANVAS=fit
T=exh4_tbf_0,exh4_tbf_1,exh4_tbf_2,exh4_tbf_0k,exh4_tbf_2k,exh4_tbf_0c,exh4_tbf_1c,exh4_tbf_2c
echo "### PRELIMINARY: as-run mix (exh3_fit) vs TRUE bf fit (frames covered so far)"
$P e1_bundle.py exh3_fit_0,exh3_fit_1,exh3_fit_2 $T 2>&1 | grep -E "frames in|baseline|^fit  |fixed f" | head -12
echo "### PRELIMINARY: bf 640x480 crop (exh_s250bf) vs TRUE bf fit"
$P e1_bundle.py exh_s250bf_A,exh_s250bf_B,exh_s250bf_C $T 2>&1 | grep -E "frames in|baseline|^fit  " | head -4
echo "### PRELIMINARY: polarity (frames covered so far)"
$P pol_combo.py s6_scr_inv,s6_scr_invc 2>&1 | tail -14
echo "### registry"; python3 registry.py > ../REGISTRY.md && wc -l ../REGISTRY.md
echo CPU_ANALYSIS_DONE
