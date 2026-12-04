# Nadir map preprocessing

Run `/data/code/preprocess` in the offline x86_64 GPU image. It reads the
reference GeoTIFFs from `/data/map` and writes all generated data and progress
logs under `/data/preprocess`. Both evaluation platforms use that same output.

The fast configuration prepares 128-channel MapLoRA tokens at levels 0–17,
six CFOG scales from 2 to 64 m/px, and a single-band fine reference at
0.5 m/px. The default submission config (`configs/the_chosen_one_final.json`) also
needs two more products, both built by the same `./preprocess` run:

- **Stock token store** (`<preprocess>/tokens_stock`): plain DINOv2 tokens for the
  coarse adapter W (`preprocess_cfg.tokens_variants: ["stock"]` in the config).
- **BoQ / MegaLoc descriptor bank** (`<preprocess>/bank/<side>/`, one folder per
  footprint side, with a `<side>.done` marker): the config turns the rankers on
  (`no_desc: false`), so `--bank auto` builds it. Without it every frame's coarse
  stage fails. A config with `no_desc: true` (for example
  `configs/the_chosen_one_w.json`) skips the bank.

Mount the frozen matcher, MapLoRA checkpoint, and cached DINOv2 assets under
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
- Budget about **100 GB of generated output** at 100 × 100 km, and allow
  **120 GB of free space** for the build. Shapes in the current code give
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
