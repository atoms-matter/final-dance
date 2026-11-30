# Stage 1 plan: measurement tools (15 Nov 2026)

## Why this stage, and why now
Last night's training was chosen without these tools and ended with a gain of about +0.01 that we cannot place. Two facts make the tools worth building:
- **The pipeline is deterministic** (a repeat run gives 0 % different answers). A replay that copies the decision logic exactly can be checked frame by frame.
- **A normal run hides most of what we need.** The fine stage stops early: windows stop at `early_exit` inliers; fallback, centre, two-pass and verify run only
  while nothing is accepted. So we never see what a later stage or a lower bar *would* have answered, and every threshold question costs a new 35-minute GPU run.

Goal: **one logged GPU run per matcher, and then any decision rule (bars, early exit, stage order, window agreement, deadline) is scored on a laptop in seconds,
exactly as the pipeline would score it.**

## What the code already gives (checked)
`fine.py` `abstain_hook` mode sets `match_minima.LOG_WINDOWS` (every window: index, inliers, H; best window's matches; windows run), `log_shadow` (each candidate's
would-be position and inlier spread) and `log_match_feats` (inlier ratio, raw matches, hull, residual, confidence). The decision code is `ir_engine._pass`
(top-5 -> two-pass -> fallback -> centre -> ambiguity -> verify), with the deadline check `can_continue` before every candidate.
Missing: per-window positions and validity flags; the stages that a normal run skips; per-window timing; where the retrieved tiles lie (to tell coarse misses
from fine misses).

## 1.1 Exhaustive logging mode (`exhaustive=True`, research only, default off)
In this mode the engine still computes the normal answer, but **also runs and logs everything the gated logic would have skipped**:
| what | normal run | exhaustive run |
|---|---|---|
| windows per candidate | stop at `early_exit` | all windows (the replay applies early exit by window order) |
| stages | fallback / centre / two-pass / verify only if nothing accepted | all of them, for every frame |
| deadline | `can_continue` stops matching | off (timings logged; the replay applies the budget) |
| per window | index, inliers, H | + validity (`homography_ok`, `gate_ok`), would-be position, inlier spread / conf, seconds |
| two-pass | best near miss only | every candidate between `two_pass_min` and the bar (cost-capped at the top 3) |
| retrieval | tile ids | + each tile's centre (lat / lon) and retrieval score |
Logged in the same per-frame JSONL (debug.fine.exh), truth NOT read by the engine (joined offline, as now).
**Checks before use**
1. Flag off -> byte-identical results to an existing run (sv_s250bf_x130) on 2 sets (the pipeline is deterministic, so any difference is a bug).
2. Flag on -> the reported answer is still the normal answer (the logging must not change it); every candidate of the normal run appears in the log with the
   same inliers.
3. Cost on 50 frames: seconds / frame vs normal (expected 3-5x) -> GPU budget for the full dev runs.

## 1.2 Replay simulator (`replay.py`, CPU)
Re-implements `_pass` on the logs: per stage thresholds (`thr_of`, incl. the low-altitude factor), validity, window early exit in the logged order, max-inlier
selection, weak-defer, ambiguity (rho, 600 m), two-pass, fallback / centre gating, verify z, deadline from the logged seconds; the answer = the chosen
window's logged position; scored with the contest bands against the corrected truth.
**Validation (the stage's main deliverable):** replay of the logged config must reproduce the normal pipeline runs we already have, frame by frame, for at least
three configs: s250bf x1.00, x1.30, x1.50 (and prod if its logs exist). Pass = >= 99.5 % identical answers and the same points; every mismatch explained (expected:
deadline-bound frames, where timing differs). Only after this passes may replay results decide anything.
Limits (stated up front): a change to what LoFTR sees (masking the fill, re-centring, canvas size, a new checkpoint) needs its own logged run.

## 1.3 Loss breakdown (from the exhaustive logs; this is Stage 2's first question)
Every dev frame that does not score +10 is put in one class:
| class | test on the logs |
|---|---|
| coarse miss | no retrieved tile (up to the last centre rank) contains the truth -> no fine matcher can fix it |
| fine miss: never matched | the true tile was retrieved but some window of it never reached a valid H |
| fine miss: rejected | a valid H on the true tile under the bar |
| deadline | the true tile's candidate was never reached in time (replay with the budget) |
| wrong answer | an accepted candidate > 8 sigma off (which stage, which window, look-alike or not) |
| position | accepted on the true place but 1-8 sigma off (which stage, ray / PnP) |
Points lost per class, per set and per height band. This decides where the next effort goes (coarse, fine, decision layer or position).

## 1.4 Proxy check (CPU, existing data)
Rank correlation (Spearman, with a bootstrap interval) between the dev-pair score and the pipeline dev score over the ~15 checkpoints that have both (s250, L,
N1, N2, N3, N6, N8, N12, N13, N17, soups). Decides whether pair-level screening may pre-select anything for training (last night suggests it may not).

## 1.5 Dev-A / dev-B for the pipeline
So that a replay-tuned rule is judged on frames it was not tuned on: the 16 dev pipeline sets by the existing dev folds (fold 0 / fold 1 of the site clusters);
tuav_val by flight block, P4_val300 by halves. Rules are tuned on A and scored on B (and swapped), as for the pair set.

## Order, cost, outputs
| step | what | compute | output |
|---|---|---|---|
| 1 | exhaustive flag in repo_bench (`ir_engine`, `match_minima`, `fine.py`) + checks 1-3 | 1 GPU, ~30 min | diff report, cost per frame |
| 2 | `replay.py` + validation against x1.00 / x1.30 / x1.50 | CPU | match report (must pass) |
| 3 | exhaustive runs on all dev sets: s250bf first, then the 3-seed soup and stock | 1-2 GPUs each, ~2-3 h (from step 1's cost) | logs |
| 4 | loss breakdown | CPU | table per set / band |
| 5 | proxy check | CPU | correlation + interval |
| 6 | dev-A / dev-B lists | CPU | set lists in the report |
Steps 4-6 can run while step 3's GPU runs go. Everything goes into STAGE1_REPORT.md with the checks' results.

## What this stage does NOT do
No threshold is chosen and no config is adopted here: the replay only becomes a tool. Stage 2 (questions on the logs) and Stage 3 (mechanics, tuned on A,
judged on B) use it.
