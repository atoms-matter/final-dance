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

## Draft 10 changes (12 Dec review) and sources
- 01: frustum now ends on the real frame corners (world.js `snap`); "End-term" removed from the chrome.
- 02 Architecture overview: rectification animation = the example frame's real warp mesh (ex-data `mesh`: raw → undistorted → levelled → north-up); coarse gets the rectified (nadir, north-up) photo, report 3.2 / 4; correction only after a verified match; no-match route separate; z ≥ 6.1 provisional coarse answer in amber.
- 03 Datasets we used: HyTES pairs are the report's Fig. 2.4 images (barren 1,317 m, urban 486 m, shrubland 465 m, hills 448 m); split table from report Table 2.5; query generation rows from report 2.2 and Table 2.5 (HyTES maps NAIP / Sentinel-2; NAIP render = NAIP 2021 over 3DEP, 2017 map).
- 04 Preprocessing: photo prep (undistort, 1–99 % stretch, nadir north-up) and map products from report 3.2; fine copy 1st–99.5th %; GLO-30 cut map + 20 km; 18 MB/km² → ≈ 180 GB (100 × 100 km), ≈ 45 GB (50 × 50 km); DEM scale error 12.6 % → 4.0 % median from report Fig. 11b.
- 05: training recipes from report 4.1 (LoRA rank 4, blocks 1–9, loss on z, HyTES 50 / TUAV 50) and 4.3 Table 2 (rank-8 LoRA, symmetric InfoNCE); 18 versions = 3 headings × 3 scales × 2 polarities (report Fig. 7).
- 06: V(p) = Σᵢ wᵢ / (60 + rᵢ(p)) (report Eq. 5); z = (s − μ)/σ over ≤ 200 peaks (Eq. 2); looks gain over off = ablations `exp_looks` (80 +77, 120 +134, 160 +156, 200 +119, 240 +37, 320 +50); crop ≈ 600 m (report 5.2).
- 08: block labels from report Fig. 14 / 5.3; training mixes from report Table 2.6 (HyTES <1 km + TUAV 20 %; 1–3 km + TUAV 40 %).
- 09: flowchart wording (no step numbers; coarse consensus; bar 145 / 218 for ranks 10–30).
- 10: "IMU" → "metadata" everywhere; h from GLO-30 DEM.
- PDF exported with headless Firefox (`src/ffx_export.mjs`): headless Vivaldi stopped starting renderers after its update.

## Edit mode (12 Dec)
Press E in the deck; a toolbar appears. Click to select any text, picture or box (Shift+click: several); diagram items show dashed outlines (amber = text, blue = picture/box).
Drag or arrow keys to move (Shift = 10 px) · + / − to resize · colour picker · Delete to hide · double-click or Enter to retype · R resets an item's layout · Esc clears the selection.
Edits are kept in the browser at once; Ctrl+S downloads `edits.js` → put it in `draft10/js/` to make them permanent (other browsers and the PDF export read it). "Undo all" clears everything.
Not movable: lines, arrows, chart bars, the drone and the 3D scenes (titles and labels on top of them are). Files: `js/edit.js`, `js/edit-pre.js`, `js/edits.js`; hooks in `tx`, `wrapTx`, `box`, `cover`, `pic` (scenes.js) and `paint`/`key` (deck.js).

## 12 Dec: GPU kernel backups (slides 101–105) and the slide 100 fix — cuda-speedups chat f8d4bec9
Source file: `src/backups/sections_8_kernels.py` (inserted after "Are your GPU kernels correct"); rebuild with `python3 draft10/src/backups/add_backups.py`.

| # | Slide | Numbers and source |
|---|---|---|
| 100 | Are your GPU kernels correct (fix) | "5 of 5 modules" → **7 of 7 kernel files**: the 5 Dec board logs (J0109/J0110, main 06613fd, same kernels as 9cd7c2d) list 5 `speed_v2` modules ok; `v2_cmatch` and `geoloc_kernels` warn only on failure and no warning was written |
| 101 | How are the GPU kernels built and run | 7 files, 45 kernels: `__global__` count in engine 9cd7c2d `cuda_ops/*.cu` (10, 3, 6, 2, 1, 13, 10); NVRTC compile, sm_87 cubin else PTX: `cuda_ops/nvrtc.py`; launched on `torch.cuda.current_stream`; CPU test build `cpu_shim.h` |
| 102 | Best-cell search | 4,800 × 4,800 fp16 = 46 MB at 640 × 480 (80 × 60 cells); 164 → 74 ms (832 × 640) and 37 → 27.5 ms (640 × 480): Jetson bench J0100 (runs/2026-12-05_fine-kernel-opportunities/logs/J0100); 60 / 60 identical: tests/check_fine_kernels_v2.py; 100 % shared matches: J0100 bench fidelity |
| 103 | Fused LoFTR layer | structure: `nadirx/loftr_v2.py` (qkv one product, `la_kv`, `la_q`, `ln_cat`, `ln_add`); 139 → 122 ms / 239 → 210 ms: J0100 bench `v2l` |
| 104 | Map transformed once | tile 256 (`dino_tokens.TILE`), batches of 8 (`corr_batch`), bf16 spectrum + fp32 sums: `coarse/rankers/tokcorr_v2.py`; 11.0 → 4.1 s, +2.6 GB, 18 versions: main slide 11 / slide 98; +10 of 10,000: ablations exp_fp32 (PARAM 821101) |
| 105 | Where one window spends its time | before 102.1 / 139.4 / 37.3 = 281.5 ms and 176 / 239 / 164 = 580.6 ms; all four 233.0 / 435.9 ms; per change: J0100 bench; per place 1.22 → 1.03 s and places 11.0 → 12.6: J0100 frames (30 hardest d1) |
