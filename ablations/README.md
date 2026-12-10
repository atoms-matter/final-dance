# Ablations of the submitted pipeline

One folder per ablation: `exp_<what>/`. Each one switches off or swaps **one** part of the submitted pipeline and measures what it was worth.

## Rule: every ablation runs on the submitted code

**Every ablation test runs on the final submitted code: atoms-matter/final-dance `main`, engine `current_best/engine` at commit
`9cd7c2d`, as frozen and submitted on 6 Dec 2026** (freeze value `268c499d…f572`; byte-identical to main `0454a99`).

- The baseline arm is that code with the submission config `configs/the_chosen_one_final.json`, unchanged except run paths and the answer limit.
- The ablation arm differs by **one** switch. Keep the code patch as small as possible, save it as `code/*.patch`, and save both resolved configs.
- Before trusting a result, check that the baseline arm reproduces a known number for the submitted code (d1 4816 at `answer_s` 120 on
  PARAM, or the kit run 0.9636 / 0.9062).
- Results from older branches or arms ("the chosen one", MVP_Orin, full_v) may be cited as background. They are **not** ablations of the
  submission, and must be labelled as such.
- Before staging, confirm the engine with `git diff --stat 9cd7c2d <your ref> -- current_best/engine` (empty output), or with `diff -rq`
  against the frozen solution's `code/` folder.

## Experiments

| folder | what is switched | sets | result (switch on − off) | time cost | date / job |
|---|---|---|---|---|---|
| [exp_w_vs_no_w](exp_w_vs_no_w/) | coarse photo adapter W on / off | d1 500, dev2 500 | d1 **+30** [−14, +78], dev2 **+18** [−37, +79]; wrong 0 vs 1 | none (−0.07 / −0.02 s per frame) | 10 Dec 2026, PARAM 820657 |

## Layout of each experiment folder

```
exp_<what>/
  README.md            question, setup table, results with figures, verdict, caveats, reproduce, resources
  HIGHLIGHTS.md        one page for slides
  PRESENTATION_QA.md   likely reviewer questions with short answers and where the evidence is
  figures/             PNGs made by code/make_results.py
  results/             tables.md, per-frame CSVs, summary.json
  code/                job script, the one-switch patch, resolved configs, extract_frames.py (logs -> per-frame CSV), make_results.py (CSV -> tables, figures)
  logs/                serve stdout/stderr (gzipped) and the Slurm log; PARAM paths replaced by placeholders
```

Never commit ground truth, maps or weights: they stay on PARAM, and `code/` says where the scripts expect them.
