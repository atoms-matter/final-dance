# Nadir map preprocessing

Run `/data/code/preprocess` in the offline x86_64 GPU image. It reads the
reference GeoTIFFs from `/data/map` and writes all generated data and progress
logs under `/data/preprocess`. Both evaluation platforms use that same output.

The default submission config (`configs/the_chosen_one_final.json`) prepares
**128-channel stock DINOv2 tokens** at the levels the altitude range needs (of 0–17),
six CFOG scales from 2 to 64 m/px, a single-band fine reference at 0.5 m/px, and
the BoQ / MegaLoc bank. It uses no MapLoRA store (`maplora: none`); a config
without `tokens_variants` builds the older MapLoRA store (`<preprocess>/tokens`) instead.

- **Stock token store** (`<preprocess>/tokens_stock`): plain DINOv2 tokens for the
  coarse adapter W (`preprocess_cfg.tokens_variants: ["stock"]` in the config).
  Its 768 -> 128 PCA: with `preprocess_cfg.pca_fit: "map_wide"` (or `--pca-fit map_wide`)
  it is fitted once, on real-ground tokens from reads spread over the whole map,
  and saved (`tokens_stock/pca.pt`, `pca_fit.json`) before any band; the old
  default `first_batch` fits it on the first 32 reads of the lowest level (the
  map's top-left edge: on d1 all blank fill; audit 5 Dec). Only `map_wide` can be
  built split over several GPUs (`tools/param/prep_split.sh`).
- **BoQ / MegaLoc descriptor bank** (`<preprocess>/bank/<side>/`, one folder per
  footprint side, with a `<side>.done` marker): the config turns the rankers on
  (`no_desc: false`), so `--bank auto` builds it. Without it every frame's coarse
  stage fails. A config with `no_desc: true` (for example
  `configs/the_chosen_one_w.json`) skips the bank.

Mount the frozen matcher, the BoQ / MegaLoc heads, and cached DINOv2 assets (and a MapLoRA checkpoint, only for a MapLoRA config) under
`/data/models`. Place the declared, region-cropped terrain tiles in
`/data/models/dem`. Preprocessing crops them to the loaded reference and
records terrain coverage in `/data/preprocess/preprocess.log` and
`/data/preprocess/dem/dem.json`.

## Expected runtime and output

- Allow approximately **3–8 hours on a single A100-class GPU** for a dense
  100 × 100 km map with comparable SSD or scratch storage. This is a planning
  estimate. The dev2 run on a roughly 20 × 21 km CartoSat-3 mosaic spent about
  ten minutes on stretch, fine reference, CFOG copies, and tokens after
  excluding the unused descriptor banks. The raw TIFF layout, storage
  bandwidth, and integer resampling work affect the scaling.
- **The descriptor bank adds preprocessing time and storage.** The d1 bank used
  on the Orin board (sides 256 and 512 m) is about 5.6 GB. The bank build time on
  the evaluation GPU has not been measured. It runs the BoQ and MegaLoc networks
  over map tiles for each side the frames need, so budget extra time on top of the
  estimate above, and extra space on top of the figure below. The runtimes above
  were measured without the bank.
- Budget about **100 GB of generated output** at 100 × 100 km **without the bank**,
  and allow **120 GB of free space** for that. **With the bank (the submission
  config) the audit's projection is about 165 GB of output, and about 125 GB in
  use at the peak while the 256 m side is still fp16 before its int8 conversion**
  (5 Dec audit, from the d1 build scaled to 100 km; not a measured contest build). Shapes in the current code give
  approximately 73.1 GB of int8 tokens and validity masks, 3.3 GB of CFOG
  copies, and a 40 GB fine reference before TIFF compression. Fine reference
  compression depends on the map. Those sizes exclude the read-only source
  map and any temporary rasters for mixed-zone input maps.
- The packaged GPU smoke test built all 18 levels, all six CFOG scales,
  the fine reference, and the cropped terrain model on a 1.15 × 0.84 km
  uint16 PAN fixture in 84 seconds. Its output was 23.5 MB and was loaded
  successfully by the packaged `run serve` entry point.

On a retry with identical inputs, completed units are reused. For a different
map or MapLoRA checkpoint, start with a fresh output directory. The build is
complete when it exits successfully and writes `manifest.json`.
