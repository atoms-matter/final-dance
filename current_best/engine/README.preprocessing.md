# Nadir map preprocessing

Run `/data/code/preprocess` in the offline x86_64 GPU image. It reads the
reference GeoTIFFs from `/data/map` and writes all generated data and progress
logs under `/data/preprocess`. Both evaluation platforms use that same output.

The fast configuration prepares 128-channel MapLoRA tokens at levels 0–17,
six CFOG scales from 2 to 64 m/px, and a single-band fine reference at
0.5 m/px. It leaves the unused BoQ and MegaLoc banks disabled.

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
