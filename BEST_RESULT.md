# Best result

**Current best: the frozen midterm submission, 0.8632.** Decision by the project owner, 2026-11-12. Every other "best" claim in this repo has been moved to `docs/archive/` and is listed, with what produced each number, in `docs/RESULTS_HISTORY.md`.

| | |
|---|---|
| Pipeline | merged pipeline = full_v (branch `full_v`, commit `ef0c3af`) + Orin speed-ups (merged commit `87d0675`) |
| Score | **0.8632** on 500 d1 frames (organiser dev data), contest-style preprocess, serve path, two frame orders |
| Outcome | 459 answered, 1 wrong; median 1.8 s per frame, max 10.1 s (cluster A100) |
| Agreement | identical status and position on 500/500 frames to the repo_v4 eval on the same preprocess |
| Submission | `5709_midterm_submission.zip`, sha256 `83a134d2558ba830c7a722f92d7e55f1e31661ba28a8cdb904b32dd698db885d`; `solution.tar` sha256 `e59840caf2fd0aa784cdcd12b18468a1b597f91a06241b58c6e9a938d8800659` |
| Frozen copy | `~/Desktop/Nadir-best` (code, evidence, report, figures); source repo `~/Desktop/Nadir-full_v/repo_v4` |

Scoring: `nadir/scoring.py` (official sigma bands: within 1 / 2 / 4 / 8 sigma = +10 / +6 / +3 / 0, beyond 8 sigma -20, no match 0; accuracy = points / (10 x frames)).

Caveat on the number: the report quotes 0.877 for a d1-only preprocess. 0.8632 is the contest-style preprocess and is the figure to use. d1 is report-only in the team's own rules (thresholds were chosen on other sets), there is no timing of this pipeline on a Jetson Orin NX, and nothing is validated above 350 m.

This branch (`dev-v1`) is the thermal-UAV / oblique line (MINIMA-LoFTR pipeline, `./run`). Its own scores (Thermal-UAV 800 runs 0.8007 / 0.8033, Thermal-Oblique 0.26 to 0.49, P4 val80 0.805) are different test sets and are not competing with the number above; they are kept in `docs/RESULTS_HISTORY.md`.
