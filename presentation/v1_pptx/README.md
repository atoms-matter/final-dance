# Team 5709 end-term deck

- `5709_endterm_presentation.pptx` is the deck to present from. It has 44 slides; two of them carry videos that start automatically with transitions, morphs into each section and entrance builds. Slides 12 and 30 build on click; every other slide builds by itself.
- `5709_endterm_presentation.pdf` is the copy to submit. It is exported from the .pptx with LibreOffice, so the two always match. The PDF shows every slide in its final, fully built state.

## Fonts

The deck uses Space Grotesk (headings), Inter (text) and JetBrains Mono (labels), all under the SIL Open Font License. They are in `fonts/`. Install them on any laptop that will present the .pptx; without them PowerPoint substitutes other fonts. The PDF already embeds them.

## Rebuild

```
cd build
npm install                # pptxgenjs 4.0.1
python3 gen_assets.py      # backgrounds, Thermal-UAV thumbnails, DEM panel, 7332d21a match panels
python3 gen_motion.py match peaks   # code-rendered videos (every frame a function of t), needs ffmpeg and the pnpdiag2 dump
python3 gen_dev2.py        # dev2 visuals; needs dev2 frames, metadata.csv and pre/fine/reference_map/dev2/ref.tif (Modal volume nadir-w, /dev2)
node build.js deck_raw.pptx
python3 motion.py deck_raw.pptx ../5709_endterm_presentation.pptx
soffice --headless --convert-to pdf ../5709_endterm_presentation.pptx --outdir ..
```

## Sources of the numbers

- Scores, retrieval, the pose-layer test and the displaced-search test come from `CLEAN_MAIN_BENCHMARK.md` on final-dance main (commit 0454a99), which benchmarks main `9cd7c2d`.
- Method details, board timings and memory come from the end-term report.
- Board scores are the verified `06613fd` run on the first 250 dev1 frames. Main `9cd7c2d` has not been run on the board, and the frozen-container figures are not used.

## Examples

All worked examples use dev2: the title image (frame faa046b1 at 341 m on the dev2 map), the task slide, the running example 7332d21a (photo preparation, 18 versions, match, tilt geometry and its 6.6 m answer on main), and CFOG (frame 77004475). Overlays are placed at ground truth and aligned for display by a gradient correlation.
