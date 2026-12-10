# Ablation: coarse adapter W on vs off

**Question.** How much does the coarse adapter W add to the final submitted pipeline? We compare score and time per frame, on d1 and dev2.

**Answer in one line.** W adds **+30 points on d1 and +18 on dev2** (+48 over 1000 frames). It removes the one wrong answer the
pipeline gives without it, and it costs **no time**. On 500 frames per set, each gain is within noise: every 95% interval includes 0.

| | d1 (500) | dev2 (500) |
|---|---|---|
| with W (submitted) | **0.9632** (4816 pts, 484 answered, 0 wrong) | **0.9068** (4534 pts, 487 answered, 0 wrong) |
| without W | 0.9572 (4786 pts, 481 answered, 0 wrong) | 0.9032 (4516 pts, 490 answered, **1 wrong**) |
| W − no W, points [95% CI] | **+30** [−14, +78] | **+18** [−37, +79] |
| frames better / worse with W | 5 / 2 | 12 / 9 |
| time per frame W − no W, mean [95% CI] | −0.07 s [−0.13, −0.02] | −0.02 s [−0.11, +0.08] |

Short version for slides: [HIGHLIGHTS.md](HIGHLIGHTS.md). Likely questions and answers: [PRESENTATION_QA.md](PRESENTATION_QA.md).

---

## 1. What W is

W is a photo-side LoRA on the DINOv2 token extractor used by coarse retrieval:
- rank 4, alpha 2.0, facet v9;
- file `current_best/engine/weights/coarse_photo_lora.pt`, 1.4 MB, sha256 `3d2b9e4a…`.

It changes only how the **drone thermal photo** is embedded. The satellite map tokens stay the stock ones (`tokens_stock`), so turning W
off needs no new preprocessing. The same extractor also feeds the BoQ / MegaLoc descriptors, so "no W" changes those embeddings too.

W comes from the v4 coarse adapter round (PARAM 808807, 16 Nov 2026, recipe R, step 240, threshold `last_answer_z` 6.1). Its training data
was HyTES and Thermal-UAV, with a clean spatial split. **d1 and dev2 were not in its training data.**

## 2. Setup

| item | value |
|---|---|
| code | atoms-matter/final-dance `main` 0454a99, `current_best/engine` = engine **9cd7c2d**, the code frozen and submitted on 6 Dec 2026. It is byte-identical to the frozen solution's `code/` (checked with `diff -rq`). |
| config | `configs/the_chosen_one_final.json` (the submission config), with these run overrides: `answer_s` 120, `startup_s` 1800, `models`, `preprocess`, `images` paths |
| the one change | the no-W arm sets `"coarse_photo_lora": null`. Main's `photo_lora_path()` asserts W's checksum, so a 3-line patch returns `None` for null, and the extractor then loads no LoRA: [code/no_w.patch](code/no_w.patch). The resolved configs differ in that key only: [code/configs/](code/configs/). |
| frames | all 500 d1 (`full_v/eval/sets/d1raw` on PARAM) and all 500 dev2 (`full_v/eval/sets/dev2`); search centres displaced 0.1–5 km from the truth, as in the official test |
| preprocessing | `<preprocess>/pre_{d1,dev2}` (the 5 Dec preprocessing used by the main-equivalence runs); shared by both arms |
| models | `<models>`: the frozen solution's model folder |
| hardware | PARAM job **820657**, rpgpu026, 2 × A100 80 GB; 4 serve processes (2 per card); run outside the container with `./run serve` |
| run | 10 Dec 2026, 22:45–23:05 IST (21 min); 8 of 8 serve tasks finished, 0 tracebacks |
| scoring | official points rule (10 / 6 / 3 / 0 at 1, 2, 4, 8 σ, −20 beyond; σ = hypot(8, 3·alt/fx)); paired bootstrap over frames, 5000 resamples |

**Why `answer_s` 120 rather than the shipped 28.5 s.** With no time cut-offs the pipeline is deterministic: main run twice gave byte-identical
output on all 1000 frames (team run notes `2026-12-05 final-cleanup-equiv`). Every frame that changes here therefore changes because of W, not
because of timing noise. The cost: this measures accuracy, not behaviour under the Jetson time limit (see section 5).

**Check that the setup matches the submission.** The W arm reproduces main's 5 Dec score exactly (d1 4816). It is also within 4 points
of the frozen submission run inside the kit container (d1 4818, dev2 4531; team run notes `2026-12-06 frozen-param-check`).

## 3. Results

All numbers: [results/tables.md](results/tables.md). Per-frame data: [results/per_frame_d1.csv](results/per_frame_d1.csv),
[results/per_frame_dev2.csv](results/per_frame_dev2.csv). Machine-readable summary: [results/summary.json](results/summary.json).

### 3.1 Score
![score](figures/fig1_score.png)
Note: the y-axis starts at 0.88 so the gap is visible; read the printed values.

![paired gain](figures/fig2_paired_gain.png)

Combined over 1000 frames, W adds **+48 points (+0.0048) [−24, +125]**: 17 frames are better and 11 worse.

### 3.2 Which frames change, and why
![changed frames](figures/fig3_changed_frames.png)

Only **28 of 1000 frames** score differently; the other 972 are identical.

- **d1 (7 frames, +30).** The gain is mostly *answers W gives that no-W does not*: 4 frames go from no answer to 10 points. In two of them,
  W fixes the coarse rank-1 spot. Frame `bd2ab551` moves from 7.6 km off to 5 m; `ce780223` moves from 703 m to 8 m. In the other two
  (`46639cbf`, `176cc545`), both arms find the same rank-1 spot, but only W accepts it: its match is more confident. The two losses are
  one 10 → 6 and one 10 → no answer.
- **dev2 (21 frames, +18).** Most changes are **6 ↔ 10 swaps on high-altitude frames** (1–2 km), where the error sits close to the
  1σ boundary. W wins 8 of these swaps and loses 6. The single largest item is **frame `fe8a7e58`**: without W it is a **wrong answer
  (−20, 7.2 km off)**; with W the pipeline declines it (0). That one frame accounts for 20 of dev2's 18 net points, so dev2 is otherwise flat.

### 3.3 Coarse retrieval
![coarse rank-1](figures/fig5_coarse_rank1.png)

| set | rank-1 spot within 128 m of the truth: with W | without W |
|---|---|---|
| d1 | 483 | 474 (+9 with W) |
| dev2 | 459 | 448 (+11 with W) |

This is the mechanism: W puts the right place at rank 1 more often, so the fine stage starts from the right spot. The fine stage recovers
many of the misses anyway (it searches the next ranks too). So +9 / +11 better rank-1 frames turn into +3 answered frames on d1, and on
dev2 into more precise answers (6 → 10) plus one avoided wrong answer, not more answers (487 vs 490).

### 3.4 Time per frame
![time per frame](figures/fig4_time_per_frame.png)

| set | stage | with W mean / median | without W mean / median | W − no W mean [95% CI] |
|---|---|---|---|---|
| d1 | whole frame | 2.14 / 1.92 s | 2.21 / 1.90 s | **−0.07 s** [−0.13, −0.02] |
| d1 | coarse | 0.94 / 0.95 s | 0.94 / 0.96 s | 0.00 s [−0.01, +0.01] |
| dev2 | whole frame | 2.52 / 2.00 s | 2.54 / 1.99 s | −0.02 s [−0.11, +0.08] |
| dev2 | coarse | 0.51 / 0.43 s | 0.46 / 0.40 s | +0.05 s [+0.04, +0.07] |

The LoRA's own compute is too small to measure. On d1 W is slightly faster overall: a better rank 1 lets the fine stage accept earlier, so
fewer frames go to fallback ranks. These are A100 times with 2 processes per card. Only the difference between the arms means anything,
not the absolute seconds.

## 4. Verdict

- **Keep W.** It adds +48 points over 1000 frames, its share of wrong answers is 0 vs 1, and it costs no time. It changes nothing in
  preprocessing, and it is a 1.4 MB file.
- **Be honest about the size.** On 500 frames per set the gain is not significant: every 95% interval includes 0. The robust claim is
  "W does not hurt anywhere and helps where the coarse stage is the bottleneck".

## 5. Caveats (things that make these numbers differ from others)

1. **Time limit.** At 120 s, the no-W arm always had time for its fallback searches. On the Jetson at 27 s, the earlier test (4 Dec,
   team run notes `2026-12-04 chosen-w-changed-frames`) found a much larger gap: **+84 points on 52 hard d1 frames**. Without W, 4 frames ran past 27 s
   (0 with W). That test used an older no-W arm ("the chosen one") and a stitched full-d1 number (W 4746 vs ≈ 4662), so it is not a clean
   measurement of W alone. The real-time gain of W on the submitted code is **not yet measured**; the right follow-up is this same pair at
   `answer_s` 28.5 under Orin emulation (MPS 5%, 4 cores).
2. **GPU placement.** The task split put every W process on GPU 0 and every no-W process on GPU 1 (same A100 model). Timing differences
   of a few hundredths of a second could be card-to-card. The identical d1 coarse time (0.94 vs 0.94 s) suggests the cards matched.
3. **Preprocessing.** We used the 5 Dec preprocessing that main's equivalence runs used, not the frozen kit's fresh preprocessing (which has
   container paths inside). Both arms share it, so the comparison is fair. Absolute scores match the kit run within 4 points.
4. **Not in the container.** Same engine and models, but host Python env `envs/nadir`, not the submission image.
5. **Descriptors.** Turning W off also changes the BoQ / MegaLoc embeddings, which share the extractor. "No W" means no LoRA anywhere in
   coarse retrieval, not just in the token search.

## 6. Reproduce

On PARAM: make a run folder `T` holding `code/W` (`current_best/engine` at 9cd7c2d) and `code/noW` (the same + `code/no_w.patch`), then

```bash
sbatch --export=ALL,T=$T,PRE=<preprocess>,M=<models>,PY=<python> code/run.sbatch
```

Tables and figures from the committed per-frame CSVs (no PARAM needed):

```bash
python3 code/make_results.py
```

Per-frame CSVs from the committed logs (needs the two sets' `metadata.csv`, which hold ground truth and stay on PARAM):

```bash
python3 code/extract_frames.py <folder with meta_d1raw.csv and meta_dev2.csv>
```

## 7. Folder

| path | what |
|---|---|
| `README.md` | this write-up |
| `HIGHLIGHTS.md` | one page for slides |
| `PRESENTATION_QA.md` | questions a reviewer is likely to ask, with answers and where the evidence is |
| `figures/` | fig1 score, fig2 paired gain, fig3 changed frames, fig4 time per frame, fig5 coarse rank 1 |
| `results/` | `tables.md` (every table, including all 28 changed frames), `per_frame_{d1,dev2}.csv` (points, error, time, coarse rank-1 error per frame and arm; no ground-truth coordinates), `summary.json` |
| `code/` | `run.sbatch` (job), `no_w.patch` (the only code change), `configs/` (resolved configs of both arms), `extract_frames.py`, `make_results.py` |
| `logs/` | gzipped serve stdout (`RESULT` lines) and stderr (start-up checks, per-frame debug and timing) of all 8 tasks, Slurm log. PARAM folder names are replaced by `<run_dir>`, `<preprocess>`, `<models>` |

## 8. Resources

- Code: https://github.com/atoms-matter/final-dance/tree/0454a992260355665f707a9e7b5df7320c8fa91d (`current_best/engine`); engine commit
  https://github.com/atoms-matter/final-dance/tree/9cd7c2d
- PARAM job 820657 (rpgpu026, 10 Dec 2026). Frames: `/scratch/yashm.iitp/full_v/eval/sets/{d1raw,dev2}`.
- Related in this repo: `CLEAN_MAIN_BENCHMARK.md` and `benchmark_logs/main_9cd7c2d/` (the same engine on 26 cases).
- Related team run notes (not in the repo): `2026-12-05 final-cleanup-equiv` (main W at 120 s on the same frames), `2026-12-06 frozen-param-check`
  (submission in the kit: 0.9636 / 0.9062), `2026-12-04 chosen-w-changed-frames` and `2026-12-04 chosen-w-full-d1` (Jetson W tests),
  `2026-12-06 orin-vs-param-d1-diff` (why the Jetson d1 score is higher).
