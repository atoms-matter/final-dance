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

## Draft 8 (`draft8/`, PDF `5709_draft8.pdf`)

Built on draft 7 (from Ideaforgedox) with the 11 Dec review: `python3 draft8/src/build8.py`. New 2D scenes are in `draft8/src/scenes8.js` (pasted into `js/scenes.js`); the abstention flowchart is the teammate's `slide8-share` (`js/abstain.js`, styles in `draft8.css`; each click adds one part).
PDF: Chrome is not installed on this machine, so `node draft8/src/cdp_export.mjs pdf "file://$PWD/draft8/index.html?export" out.pdf` drives Vivaldi headless (edit its scratch path first).

## Draft 9 (11 Dec, review 2)
`draft9/` (build: `python3 draft9/src/build9.py`), PDF `5709_draft9.pdf` (39 pages: 14 main + 25 backup). Changes and sources in `draft9/NUMBERS.md`.

## Draft 10 (12 Dec review)
`draft10/` (build: `python3 draft10/src/build10.py`), PDF `5709_draft10.pdf` (168 pages). Exported with headless Firefox: `node draft10/src/ffx_export.mjs pdf "file://$PWD/draft10/index.html?export" out.pdf`. Changes and sources in `draft10/NUMBERS.md`.

Slide 12 (final fine-tuning on the given map: TherA and R3 training views, animated pose sketches, the two retrained matchers, 12 Dec results) and the question backups (slides 62–168, after the team's backups and the one-photo walkthrough) come from branch `backup-slides-draft10`. They open with a contents slide, then six sections (coarse retrieval, fine matching, abstention, answer correction, data and preprocessing, edge); each starts with its list of questions, click one to jump, click the section name at the top left to go back. The fine-tune evidence is slides 102–108. Made by `python3 draft10/src/backups/add_backups.py`, which keeps every other slide in `index.html` as it is and appends or replaces only its own (marked `data-bk="q"`); run it again after `build10.py`. List of questions: `draft10/src/backups/COVERAGE.md`.
