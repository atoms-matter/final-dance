# Texture guard runs (PR 21)

PR 21 does two things:

1. **Turns the old flat-photo guard off** in `the_chosen_one_final` (`flat_tau: null`). The old guard measured detail after each frame was stretched to its own 1–99 % range, so it blocked right coarse answers on textured frames with hot spots and passed pure noise.
2. **Logs a new texture measure** on every frame: `debug.coarse.texture_share` (0 = no detail, 1 = detail everywhere), measured on the raw 16-bit counts. Blocking on it (`low_texture_min`) is built but **off** until these runs pick a threshold.

These runs answer two questions:

- **A.** Is the old guard better off? (paired run, old guard on vs off)
- **B.** Is there a `low_texture_min` threshold that removes wrong answers without losing right ones? (read from run A's logs)

## Arms

| Arm | What | Role |
|---|---|---|
| `tcf_flat_on` | `the_chosen_one_final` with the old guard on (`flat_tau` 4.13, as before PR 21) | baseline |
| `the_chosen_one_final` | the submission config on this branch: old guard off, texture share logged, no texture blocking | candidate |

The two differ only in whether coarse last-answer matches can be blocked, so fine and verify answers should match frame for frame. The same frames, store and node must be used for both.

## 1. Get the code on PARAM

```bash
B=/scratch/yashm.iitp/full_v
cd $B && git clone -b texture-guard https://github.com/atoms-matter/final-dance fd_tex
export REPO=$B/fd_tex/current_best/engine PY=/scratch/yashm.iitp/envs/nadir/bin/python
```

Use a new folder. Do not edit `repo_final` or another teammate's copy.

The arm needs what any `the_chosen_one_final` run needs: `tokens_stock`, the BoQ / MegaLoc bank and `coarse_photo_lora.pt` in the eval stores. If your last `the_chosen_one_final` run used a different harness or code folder, use that same setup with these two arms. What matters is: the same frames, the two arms, and a masked run.

## 2. Smoke (about 15 min)

```bash
cd $REPO
N=3 TAG=tcf_smoke ARM=the_chosen_one_final SETS="d1raw P4_test300" MASKED="d1raw" \
  sbatch -t 00:45:00 --reservation=iitp tools/param/merged_score.sbatch
```

Check that the new field is logged (a number, not null):

```bash
head -1 $B/eval/results/tcf_smoke/P4_test300_exact.jsonl | python -c "import json,sys; print(json.load(sys.stdin)['debug']['coarse']['texture_share'])"
```

If it prints `None`, the job ran old code: check `REPO`.

## 3. The two runs

Run them one after another on the same node. The baseline goes first because the candidate's report compares against it.

```bash
cd $REPO
TAG=tcf_flat_on ARM=tcf_flat_on sbatch --reservation=iitp tools/param/merged_score.sbatch
# after it finishes:
TAG=tcf_tex ARM=the_chosen_one_final BASE=tcf_flat_on sbatch --reservation=iitp tools/param/merged_score.sbatch
```

`merged_score.sbatch` runs the full set list (d1raw, HN120raw, P4_test300, 7 HyTES flights) exact, then d1raw and HN120raw truth-masked (`<TAG>_masked`: every answer there is a false accept). The second job writes `results/tcf_tex/MERGED_REPORT.md` against the baseline.

The first job also writes a report against `looks_looks_top` (ignore it). If it stops with `baseline ... is missing`, add `BASE=<any results folder that has a _masked twin>`.

## 4. Read the results

**A. Old guard on vs off**

```bash
$PY tools/merged_report.py $B/eval --tag tcf_tex --base tcf_flat_on
```

Read `MERGED_REPORT.md` and look at:
- frames that changed: they should all be coarse rows (`why` `last_answer` vs `flat_guard`);
- wrong answers (−20) on the held-out sets: should not go up;
- masked false accepts: should not go up;
- points: should go up or stay the same.

**B. Texture threshold**

```bash
$PY tools/texture_report.py $B/eval/results/tcf_tex --masked $B/eval/results/tcf_tex_masked > $B/eval/results/tcf_tex/TEXTURE_REPORT.md
```

It prints three tables:
- **Per set:** texture_share min / p5 / median, and right answers below 0.5.
- **By texture_share bin:** right answers, wrong answers, how often coarse rank 1 was right, masked answers.
- **Threshold sweep:** for each `low_texture_min`, the answers it would refuse and the points change. One column for scope `coarse` (coarse matches only) and one for scope `all` (no matching at all), plus the masked false accepts it removes.

d1raw and dev2 are left out of the threshold tables (`--skip`) because they must not be used to pick thresholds; they are still listed per set.

## 5. Decide (rules fixed before the runs)

**A.** Keep the old guard off if the held-out sets have no more wrong answers, the masked runs have no more false accepts, and the points do not drop. Otherwise put it back: delete the `"flat_tau": null` line from **both** `configs/the_chosen_one_final.json` and `tools/param/arms/the_chosen_one_final.json`.

**B.** Turn on `low_texture_min` only if some threshold in the sweep has **points change ≥ 0 and at least one wrong or masked answer removed**. Take the lowest such threshold. Prefer scope `coarse`. Use `all` only if its row also passes. If no threshold passes, leave it off; the logging stays.

To turn it on, add the same lines to **both** config files (`tests/test_submission_config.py` checks that they are identical):

```json
 "low_texture_min": 0.3,
 "low_texture_scope": "coarse",
```

Refused frames show `why: low_texture` in the results.

## Send back

`MERGED_REPORT.md`, `TEXTURE_REPORT.md`, both job ids, and the commit you ran (`git -C $B/fd_tex log --oneline -1`).
