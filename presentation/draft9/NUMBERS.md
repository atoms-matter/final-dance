# Draft 7: slide order and where each number comes from

Build: `python3 src/build7.py` (reads `src/index_draft6_fine.html`, writes `index.html`). PDF: `src/export_pdf.sh` →
`../presentation/5709_endterm_presentation.pdf`. New styles live in `draft7.css`; `js/deck.js` has the new section names.

| # | Slide | Built from | Numbers and source |
|---|---|---|---|
| 1 | Title (3D map) | draft 6 | — |
| 2 | Full pipeline (required, first after title) | draft 6 `arch` scene | — |
| 3 | Data | new | 320 × 256, 100 m – 3 km, ≤ 5 km, 0.28 m, 5,364 photos / 26 cases / 5 kinds: DATA-PREP-ALL main slide |
| 4 | Preprocessing (3D layer stack) | draft 6 + new side text | 18 levels 0.5 → 22 m, 5 km disc: DATA-PREP-ALL; ≈ 180 GB: draft 6 NUMBERS.md (see doubt 1) |
| 5 | Coarse: three ways | draft 6 `coarse` scene, new title | 79 km² |
| 6 | Coarse: z gate, vote, recall | new | z ≥ 6.1 on 84 %, 843 / 843, 36 rescued, 0.966/0.914 · 0.982/0.974 · 0.986/0.982: COARSE-ALL main slide (A100 benchmark run, prior within 5 km) |
| 7–8 | Fine matching | draft 6 fine-content, unchanged | teammate's slides |
| 9 | Abstention + rescue | new | 145 / 218, 8σ + half, 0 wrong, 16 · 12, −305, 13 in 1,368 vs 98 with veto off: ABSTENTION-ALL main slide + story (A100 confirm run) |
| 10 | Answer correction | draft 6 `walk` scene + new tiles | 78 → 7.9 m dev2: FINE-ALL B10; +0.084 DEM: FINE-ALL B11; 3,763 → 4,438: ABSTENTION-ALL B10 |
| 11 | Edge (Jetson Orin NX) | new, after EDGE-PACK 1.0 | staircase 25.3 / 18.4 / 17.2 / 16.0 / 14.4 s, five methods, 0.884 → 0.967, 15.1 s, 11.5 GB: EDGE-PACK 1.0 |
| 12 | Fine-tuning on the given map | new, empty on purpose | — |
| 13 | Results (required) | draft 6, unchanged | see draft 6 rows below |
| 14 | Limitations + thank you | new | draft 6 "where we lose points" + report §7.4 limitations |
| B | Backup divider + 22 draft 6 backups + draft 6 board slide | draft 6 | — |

Draft 6 results rows (unchanged): dev1 A100 500 / 483 / 17, 0.03 / 4.2 / 11.1 m, 0.9636, 1.9 / 11.9 s; dev2 A100 500 / 487 / 13,
0.24 / 10.3 / 66.2 m, 0.9062, 2.3 / 14.7 s; dev1 Orin NX 500 / 485 / 15, 0.40 / 4.2 / 11.7 m, 0.9668, mean 15.9 / median 15.1 /
max 28.6 s (`runsandexps/runs/2026-12-06_frozen-param-check`, `2026-12-06_nx-9cd7c2d-d1-full`).

## Doubts to settle before the deck is final
1. **Map size:** draft 6 and its backup table say ≈ 180 GB (sharp copy 36 GB compressed); DATA-PREP-ALL says ≈ 184 GB (sharp copy
   40 GB before compression, doubts P3/P4). Draft 7 keeps 180 everywhere. Build time also differs: backup says 11–33 h on one A100;
   DATA-PREP-ALL says ≈ 80 min on 2 A100 without the window bank (P2). Main slides avoid the build time.
2. **Two A100 runs:** the results slide uses the frozen kit-harness check (no match 17 / 13); the abstention slide uses the A100
   confirm run, search centre within 5 km (no match 16 / 12, paired with the −305). Both are true; the speaker should name the run if asked.
3. **Fine slide 7 chart note** still says "timing units and source need verification" (teammate's slide, left untouched). The report's
   Fig. 13 has the values (final 8.73 / 20 ms, stock + brute 6.87 / 28 ms).
4. EDGE-PACK open items A5/A17 (28.5 vs 30 s line), A19 (which commit ran on the board), A20 (GB vs MiB).

## Draft 8 changes (11 Dec review)
- 3 Data: smaller photos, no 5,364 / 26-cases line, new strip "how one HyTES photo is made" (report 2.2).
- 4 Preprocessing: side text replaced by two small visuals (18 zoom levels, 5 km disc) + ≈ 180 GB; camera fixed, so labels no longer turn; layers smaller.
- 5 Coarse: no heading, three columns (token search + adapter W · BoQ + MegaLoc photo-side training · CFOG fine / coarse / structural), query-correction strip. COARSE-ALL glossary, report 4.1–4.3.
- 6 Candidate selection: wRRF (weights 2/2/1/1/1, ρ = max(128 m, 8σ)), z gate 6.1, diagonal looks with a small bar graph (COARSE-ALL CB5: +48 / +78 / +30 / +63, earlier pipeline; values not printed). 843 / 843 removed.
- 7 Fine 1: scatter with arrows (report Fig. 13) and training lineage in one picture, no build step; s250 / bb0 names removed.
- 8 Fine 2: altitude split (report 5.3, FINE-ALL glossary) + RANSAC on the example window's real pairs.
- 9 Abstention: teammate's flowchart (slide8-share), unchanged.
- 10 Answer correction: IMU tilt as metadata, PnP explained, blend rule (3° gate), dev2 medians by tilt band (FINE-ALL B10: every band improves at each step; all 78.3 → 7.9 m). The single-frame example (blend moved it 1.8 → 3.2 m) is no longer on the main slide.
- Backups: no 3D; static images instead.

## Draft 9 changes (11 Dec review 2) and where each new number comes from
- 02 pipeline: correction step (IMU + PnP), z ≥ 6.1 early answer, matcher split, 28.5 s, offline products, ranker names (CFOG, BoQ + MegaLoc).
- 03 data: overlap fixed; chips dev1 / NAIP render (was d1 / P4).
- 04 preprocessing: 5 km disc zoom (79 km² of 10,000 km², <1 %); fifth product (window vectors) labelled.
- 06: rank column explained (example place p); looks graph = ablations repo `exp_looks` (submitted 9cd7c2d, 1,360 photos, exact metadata): off −156 [−256, −61]; 80 −79, 120 −22, 200 −37, 240 −119, 320 −106 m; 0 wrong in every arm.
- 07: report Fig. 13 (4.64 / 29 ms → 8.73 / 20 ms); what LoFTR does (report 5.2), real heat maps from ex-data.
- 08: window counts 38 / 41 / 795, early stop 322 = report Fig. 16; bars 145 / 218 = report 5.5.
- 09: teammate flowchart now auto-plays (1.9 s a part); → shows the rest.
- 10: dev2 points −2,520 → 4,046 → 4,521 = FINE-ALL B10 (`fine_position_chain_output.txt`, final build, A100 benchmark; 4,521 = CLEAN_MAIN dev2). Medians in that run: 78.3 → 12.1 → 7.9 m (frozen kit check median is 7.3 m; different run).
- 11 edge: card 5 removed; 30 s limit line + "our stop 28.5 s"; captions say which frame set (bars: same photos every run = 14.4; tile: all 500 = 15.1).
- Backups 38–39 (new): EDGE-PACK §1.0 check table + B10 (216 / 252 / 19 (17) / 13 (0); 24→0, 31→2, 114→13 vs first run; max 28.6 s).
  A100 side re-read on PARAM `ideaforge_endterm_check/out/d1`: 483 answered, slowest 11.915 s; frames a0c0b0fa… and a804c33d… no_match at 5.7 / 6.2 s.
  The other 11 late board frames: board timing.csv is on the team Drive (not reachable here). Rule-off board run: not done.
- Verified on PARAM `out/d2`: 4,531 pts, 0.9062, 487 answered, median err 7.33 m, mean/max 2.31 / 14.66 s (results slide row ✓).
