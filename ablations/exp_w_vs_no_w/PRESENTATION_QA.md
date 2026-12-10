# W vs no W: questions likely in the presentation

Each answer gives the short reply first, then the evidence. Paths are relative to this folder; "team run notes" are internal write-ups kept outside the repo.

---

**1. Is the gain statistically significant?**
No, not per set. d1 is +30 [−14, +78], dev2 +18 [−37, +79], both together +48 [−24, +125] (paired bootstrap, 95%). Only 28 of 1000
frames change. What we can claim: W never hurts on balance, it removes the one wrong answer, and it costs no time. On the larger v4 test
tiers (≈1,500 frames, other regions) the full pipeline gained +0.0126, CI90 [+0.0028, +0.0226], over the shipped coarse model.
*Evidence:* `results/tables.md`; v4 adapter round, team run notes `2026-11-16 v4 808807`.

**2. Was W trained on d1 or dev2? Is this test leakage?**
No. W was trained in the v4 round (16 Nov, PARAM 808807) on HyTES and Thermal-UAV, with a 300 m spatial buffer between train and
validation frames. d1 was off-limits for training until 4 Dec, and dev2 was never a training source.
*Evidence:* team run notes `2026-11-16 v4 808807` (training data and split).

**3. Why test at a 120 s answer limit and not the real 28.5 s?**
To isolate W. At 120 s the pipeline is deterministic: the same code run twice gives byte-identical answers on all 1000 frames. So every
changed frame is caused by W, not timing. The 28.5 s test is the next step (question 4).
*Evidence:* team run notes `2026-12-05 final-cleanup-equiv` (main run twice, byte-identical).

**4. Does W matter more on the Jetson, under the time limit?**
Probably yes. On the Orin NX at 27 s (4 Dec), W scored +84 points on 52 hard d1 frames (378 vs 294), and without W 4 frames ran past
27 s (0 with W). Without W the coarse rank 1 is wrong more often, so the pipeline spends time on fallback ranks and runs out. Caveat:
that no-W arm was an older config, so the clean real-time number is still to be measured.
*Evidence:* team run notes `2026-12-04 chosen-w-changed-frames`, team run notes `2026-12-04 chosen-w-full-d1`.

**5. What does W cost in time and memory?**
Nothing measurable. The coarse stage takes 0.94 s in both arms on d1. On dev2 W costs +0.05 s in the coarse stage, but the whole frame
is 0.02 s faster on average. On the Orin NX, W against the older no-W arm ("the chosen one") was +0.01 s per frame (paired median, 100 frames), and the board RAM
peak was 11.1 GB with W. The file is 1.4 MB.
*Evidence:* `results/tables.md`; team run notes `2026-12-04 chosen-w-full-d1` (speed section).

**6. How do you know the only difference between the arms is W?**
The two resolved configs differ in one key (`coarse_photo_lora`: file vs null), and the code differs by a 3-line guard so that null
loads no LoRA. Same engine commit, frames, preprocessing, models and node. The startup logs confirm it: W loads the file with checksum
`3d2b9e4a…`; no-W logs "none".
*Evidence:* `code/no_w.patch`, `code/configs/`, `logs/serve_*_0.stderr` (line "COARSE photo LoRA").

**7. Is this the code you submitted?**
Yes. Engine 9cd7c2d, frozen and submitted on 6 Dec, byte-identical to the frozen solution's code (`diff -rq`, no output). The W arm
reproduces main's earlier result exactly (d1 4816). It is within 4 points of the frozen submission run in the kit container
(4818 / 4531).
*Evidence:* README section 2; team run notes `2026-12-06 frozen-param-check`.

**8. Why is the dev2 gain mostly one frame?**
Frame `fe8a7e58`: without W the pipeline answers 7.2 km from the truth (−20); with W it declines (0). That is +20 of dev2's +18. The
other 20 dev2 changes are 6 ↔ 10 swaps at 1–2 km altitude, where the error sits near the 1σ line. W wins 8 and loses 6, net −2: noise
around the boundary. The safety gain (one wrong answer avoided) is the real dev2 effect.
*Evidence:* `results/tables.md`, last table.

**9. Why does W help less on dev2 than on d1?**
dev2's losses are mostly in the fine stage (high-altitude frames, errors of 15–40 m), not in coarse retrieval. W fixes rank 1 on 11
more dev2 frames, but most of those were rescued by the fine stage's later ranks anyway. On d1, low-altitude frames, a wrong rank 1
more often means no answer, so fixing it adds a full 10 points.
*Evidence:* `figures/fig5_coarse_rank1.png`; per-frame CSVs (columns `*_r1_err_m`).

**10. W got better rank 1 on some frames and still scored worse. Why?**
Rank 1 is not the whole decision. The fine stage checks several ranks and keeps the best-verified match. For example, on dev2
`7f2ded61`, W's rank 1 is 4.8 km off, yet it still answers at 17 m (6 points vs 10 without W). On these frames the swing is the
fine-stage pick near the σ boundary, not the adapter being wrong.
*Evidence:* `results/tables.md`, changed-frames table.

**11. Did you try other adapters: bigger rank, map side, other training data?**
Yes. None beat W. v6 (24 Nov) tried 5 training variants (pool, late blocks, impostors, soft labels, terrain), and all scored below W
(coarse points 0.721–0.740 vs W 0.770). A rank-16 adapter was judged on 21 Nov and did not replace W. Map-side LoRAs in v7 (3 Dec): J was rejected on dev;
P passed dev but not final (P − W −0.0034 [−0.0097, +0.0026]).
*Evidence:* team run notes for PARAM jobs 811087 (v6), 809823/809901 (rank test), 816639 (v7).

**12. Does W generalise to regions it was not trained on?**
Mostly. In the v4 final tier, unseen regions gained +0.0195 in coarse points and +0.029 in the full pipeline. The exception: P4_val300
coarse was slightly below stock (0.2705 vs 0.2775, one wrong accept). d1 and dev2 are both unseen by W, and both improve here.
*Evidence:* team run notes `2026-11-16 v4 808807` (final tier).

**13. Your PARAM d1 score (0.9632) is lower than the Jetson's (0.9668). Why?**
Run-to-run noise plus an easier search centre on the board. The board harness took the centre from d1's metadata, where it equals the
truth for all 500 frames. PARAM displaces it 0.3–5 km, as the real test does. Board and PARAM agree on 491 of 500 frames.
*Evidence:* team run notes `2026-12-06 orin-vs-param-d1-diff`.

**14. Why do the figures' y-axes not start at 0?**
The scores differ in the third decimal, so a 0-based axis would show two identical bars. Every bar is labelled with its exact value, and
fig2 shows the difference itself on a 0-based axis.

**15. Could the GPU split bias the timing?**
Slightly, at most. All W processes ran on GPU 0 and all no-W on GPU 1 (same model, same node). The identical d1 coarse time (0.94 vs
0.94 s) suggests the two cards ran at the same speed. Timing claims are kept to "no measurable cost".

**16. What would change your conclusion?**
A real-time test (28.5 s, Orin emulation or the board) where W loses points, or a larger set where the interval moves below 0.
Neither has happened. Next planned test: this pair at 28.5 s under MPS 5% + 4 cores.
