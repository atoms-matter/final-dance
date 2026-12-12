# Team 5709 end-term presentation

**Present:** open `html/index.html` in Chrome and press F. It works offline. Keep the whole `html/` folder together.

| Key | Does |
|---|---|
| → / space / click | next slide (each slide animates by itself) |
| ← | previous slide |
| number, then Enter | jump to a slide |
| P | speaker notes, next slide and clock in a second window |

**Submit:** `5709_endterm_presentation.pdf`

## Change it

- Slide text and order: `html/src/build.py`, then `python3 html/src/build.py`
- 2D animations: `html/js/scenes.js` (each is a function of time)
- 3D scenes: `html/src/world.js`, then in a folder with `npm i three@0.187.0 esbuild@0.28.2`: `npx esbuild world.js --bundle --minify --format=iife --outfile=<html>/js/world.js`
- 3D map data: `html/src/gen_world.py` (needs the dev2 map and the matcher dump)
- PDF: `html/src/export_pdf.sh`

Older versions: `v1_pptx/` (PowerPoint) and `html/src/index_v2_32slides.html`.

## Draft 4 (`draft4/`, PDF `5709_draft4.pdf`)

Same keys, plus **O** for the slide list and **drag** to turn the 3D view. `html/` is the previous draft, unchanged. Real-data layers: `draft4/src/gen_dino.py`, then `gen_world2.py`.

## Draft 5 (`draft5/`, PDF `5709_draft5.pdf`)

One real photo followed end to end. Same keys as draft 4. The example's data: `gen_match.py`, `gen_cfog.py`, then `gen_ex.py` in `draft5/src/`.

## Draft 10 (`draft10/`, PDF `5709_draft10.pdf`): latest

Draft 9 plus the 12 Dec review: `python3 draft10/src/build10.py`. Title frustum on the photo's corners; architecture overview with the real rectification and separate answer / no-match routes; datasets and train/test split; preprocessing with photo steps and the DEM; ranker recipes and goals; rank fusion and z-score explained; diagonal-looks gain; LoFTR rectification then inliers; matchers by height; abstention wording; final latitude and longitude in dev2 points. Edit mode: press E (move, resize, recolour, hide, retype; Ctrl+S saves `js/edits.js`). PDF export uses headless Firefox: `node draft10/src/ffx_export.mjs pdf "file://$PWD/draft10/index.html?export" out.pdf`. Changes and sources: `draft10/NUMBERS.md`.

Backups (slides 16–109): a contents slide, then six sections (coarse retrieval, fine matching, abstention, answer correction, data and preprocessing, edge). Each section opens with a list of its questions; click a question to jump to it, click the section name at the top left of a slide to go back to the list. They replace the earlier backups (old slides 16–39); the main slides 1–15 are unchanged. Edge slides 101–105 (12 Dec) show the GPU kernels: how they are built and run, the best-cell search, the fused LoFTR layer, the shared map transform and where a window's time goes (`src/backups/sections_8_kernels.py`). They are made by `python3 draft10/src/backups/add_backups.py`, which replaces everything after the Backup divider in `index.html`; run it again after `build10.py`, which puts the old backups back. List of questions: `draft10/src/backups/COVERAGE.md`.

## Draft 9 (`draft9/`, PDF `5709_draft9.pdf`)

Draft 8 plus the second 11 Dec review: `python3 draft9/src/build9.py`. Title contrast; pipeline slide with answer correction, early answer, matcher split and 28.5 s; data and 5 km disc visuals; candidate selection with the looks ablation; what LoFTR does; matchers by height and window by window; abstention flowchart auto-plays; answer correction in dev2 points; edge slide fixes and two new edge backups (deadline proof, never rush). `js/scenes.js` is the source for all 2D scenes. Changes and the source of every new number: `draft9/NUMBERS.md`. PDF export as for draft 8 (`draft9/src/cdp_export.mjs`).

## Draft 8 (`draft8/`, PDF `5709_draft8.pdf`)

Built on draft 7 (from Ideaforgedox) with the 11 Dec review: `python3 draft8/src/build8.py`. New 2D scenes are in `draft8/src/scenes8.js` (pasted into `js/scenes.js`); the abstention flowchart is the teammate's `slide8-share` (`js/abstain.js`, styles in `draft8.css`; each click adds one part).
PDF: Chrome is not installed on this machine, so `node draft8/src/cdp_export.mjs pdf "file://$PWD/draft8/index.html?export" out.pdf` drives Vivaldi headless (edit its scratch path first).

## Draft 7 (`draft7/`, PDF `5709_draft7.pdf`)

The team's 14-slide order, as received on 11 Dec; draft 8 is built on it. See `draft7/NUMBERS.md`.

## Which PDF is which

`5709_endterm_presentation.pdf` is the first HTML deck (draft 3); `5709_draft4.pdf` … `5709_draft10.pdf` are the later drafts; `v1_pptx/` holds the original PowerPoint.
