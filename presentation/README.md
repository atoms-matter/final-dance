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

## Draft 7 (`draft7/`, PDF `5709_draft7.pdf`)

The team's 14-slide order, as received on 11 Dec; draft 8 is built on it. See `draft7/NUMBERS.md`.

## Which PDF is which

`5709_endterm_presentation.pdf` is the first HTML deck (draft 3); `5709_draft4.pdf` … `5709_draft8.pdf` are the later drafts; `v1_pptx/` holds the original PowerPoint.
