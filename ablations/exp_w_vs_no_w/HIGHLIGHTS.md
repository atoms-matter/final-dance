# W vs no W: highlights (for slides)

Submitted code (final-dance main, engine 9cd7c2d, 6 Dec). All 500 d1 + 500 dev2 frames. The only change is coarse adapter W on or off.

- **Score:** d1 **0.9632 vs 0.9572 (+30 pts)**, dev2 **0.9068 vs 0.9032 (+18 pts)**, +48 over 1000 frames.
- **Safety:** wrong answers **0 with W, 1 without** (dev2 frame 7.2 km off, −20). W makes the pipeline decline it.
- **Speed:** **no cost.** Coarse stage d1 0.94 s in both arms; whole frame −0.07 s (d1) and −0.02 s (dev2) with W.
- **Mechanism:** rank-1 coarse spot within 128 m of the truth: d1 483 vs 474, dev2 459 vs 448.
- **Footprint:** 1.4 MB LoRA, photo side only, no new map preprocessing.
- **Honest size:** only 28 of 1000 frames change; each set's 95% interval includes 0 (d1 [−14, +78], dev2 [−37, +79]).
- **Under the time limit** it likely matters more: an earlier Jetson test (27 s) saw +84 points on 52 hard d1 frames, and 4 frames timed out without W. That test used an older no-W arm, so it is indicative only.

Figures: `figures/fig1_score.png` (headline), `fig2_paired_gain.png` (difference with interval), `fig3_changed_frames.png` (the 28 frames),
`fig5_coarse_rank1.png` (mechanism), `fig4_time_per_frame.png` (no time cost).

Suggested slide line: *"A 1.4 MB photo-side adapter raises coarse rank-1 accuracy and adds +48 points over 1000 frames at no time cost,
and it removes the pipeline's only wrong answer on dev2."*
