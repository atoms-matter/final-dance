# DEM integration: what it does and how to ship it

Branch `dem-integration` (MVP_Orin), on top of `mvp_endterm`. The end-term rules allow declared public elevation models, but forbid network access
during preprocessing and evaluation. So the DEM is downloaded **before the freeze**, shipped in `models/dem/`, cut to the map by preprocessing,
and loaded from `preprocess/dem/` at start-up.

## Why

`alt` is height above the **take-off point**. The image scale depends on height above the **ground under the camera**:

    agl(P) = alt + alt_takeoff_pt_dem - DEM(P)

Over hills, `alt` alone renders the photo at the wrong scale. The matcher then sees the wrong-sized ground, and the camera-foot offset
(UAV = matched ground point minus a tilt offset proportional to height) is wrong too.

## What the engine already had (before this branch)

All in `fine_bs/nadir/ir_engine.py`, driven by `fine_over` keys. These were off in the shipped defaults and on in the `g20_best*` DEM arms.

| Key | What it does |
|---|---|
| `dem_height` | Loads `GroundHeight` (`fine_bs/nadir/dem_height.py`). For every fine **candidate**, height = alt + take-off − DEM(candidate), and the candidate's map crop is cut at the matching scale (`_tile_h`, `crop`). |
| (on with `dem_height`) `dem_ray` | Camera-foot offset scaled by the height above the **matched ground point** (`result_oblique`). |
| `dem_footprint_mean` | Mean height over the query footprint instead of one sample (off in every arm; measured no better than run-to-run noise, DEM_RESULTS §7). |
| `dem_min_change` (new, off) | Keep `alt` when the DEM moves the candidate height by less than this fraction (log terms). Measured null at 0.10 (DEM_RESULTS §7); left off. |
| `dem_gate_m` (20) | GLO-30 is a surface model: a ground/take-off difference under 20 m is treated as flat. |
| `takeoff_elev_check_m` (30) | A take-off elevation outside the DEM's range ±30 m within 15 km of the prior is treated as missing. |
| `dem_min_frac` (0.25) | Height never below 25 % of `alt`. |
| `image_tilt_dem`, `image_tilt_dem_nogate`, `image_tilt_dem_select` | The image-tilt PnP puts matched points at their DEM heights; `select` keeps it only when it explains the image better than a plane. |
| pipeline `dem_agl` | Coarse stage: frame height from the DEM at the **search centre** (prior). Off in every arm and **not recommended**: no gain over fine-only DEM at 170 frames, losses at 10-30 % error and on d1 (DEM_RESULTS §6). |

What was missing: a portable way to get the DEM onto the box. The arms pointed at `/scratch/...` folders on one cluster, preprocessing had no DEM
step, and every tile was held in RAM.

## What this branch adds

| File | Change |
|---|---|
| `nadirx/dem.py` (new) | `fetch` (network, freeze time only), `build` (offline mosaic + cut to the map + 20 km, on the tiles' own grid, NaN no-data, coverage report), `resolve` (which folder to load), `Geoid` (EGM96 N for an ellipsoidal take-off height). |
| `tools/dem_fetch.py` (new) | CLI: map → GLO-30 tiles + `SOURCES.json` (URL, sha256, attribution, datum) + geoid grid, into `models/dem/`. |
| `nadirx/preprocess.py` | `dem_stage`: `<models>/dem` → `preprocess/dem/dem.tif` + `dem.json` (+ `geoid/`). Skipped and logged if no tiles. `--dem-only` adds it to an existing preprocess folder. The manifest records the report. |
| `nadirx/pipeline.py` | At start-up, any DEM feature resolves its folder: `fine_over dem_dir` if it exists, else `<preprocess>/dem`. If neither exists: WARNING, DEM features off, frames still answered. `takeoff_datum`: `orthometric` (default) or `ellipsoid` (converted with the geoid). |
| `fine_bs/nadir/dem_height.py` | Accepts one GeoTIFF as well as a folder; bilinear weights are now computed from the clamped corner (the old code used unclamped weights at tile edges). |
| `tools/param/arms/g20_best_w_dem.json` (new) | The end-term candidate (W + DEM) with no machine path. |
| `tests/test_dem_portable.py` (new) | Synthetic GeoTIFF tests: tile names, bilinear on a plane, edges, no-data, mosaic across a seam, coverage with a missing tile, wrong-area tiles refused, folder resolution, preprocess stage, geoid. |

## How to (contest timeline)

**1. Map released (T−24…48 h), on any machine with internet:**

    python tools/dem_fetch.py --map /path/to/released/map --out /path/to/models/dem

Writes the tiles (about 40 MB per 1°×1° tile; a 100 km map + 20 km margin is 4–6 tiles), `geoid/us_nga_egm96_15.tif` and `SOURCES.json`. Check the
printed list: a tile reported **missing** means sea, or not public on the mirror. In that case use `--product glo90` for that area or accept the hole
(frames there keep `alt`).

**2. Freeze** `models/` (now containing `dem/`) with the code. Declare the DEM in the data list using the attribution in `SOURCES.json`
(Copernicus DEM, free licence; DLR / Airbus / EU / ESA).

**3. Preprocessing (organisers' GPU server, offline):** unchanged command. `nadirx/preprocess.py` writes `preprocess/dem/` automatically and logs:

    dem: <W> x <H> cells, map coverage 1.000, margin coverage 1.000, <min> .. <max> m, <size> MB

Coverage below 0.99 is logged as WARNING.

**4. Config:** use `tools/param/arms/g20_best_w_dem.json` (or add the `dem_*` / `image_tilt_dem*` keys to the shipped config without any `dem_dir`).
Leave `takeoff_datum` unset (orthometric) unless the organisers say the take-off height is ellipsoidal.

**5. Start-up log** must show:

    DEM <preprocess>/dem (map coverage 1.0, <min> .. <max> m)
    dem_height on: 1 DEM tile(s) from <preprocess>/dem

`WARNING DEM features requested but no DEM` means it is running **without** the DEM.

**Memory:** `preprocess/dem/dem.tif` for a 100 km map + margin is about 1.3° square at 1″, roughly 4,700² float32 ≈ 90 MB of RAM. The geoid is 4 MB.

**Run the tests:** `python -m unittest tests/test_dem_portable.py` (needs rasterio; no network, no real tiles).

## The vertical datum, and the bigger risk: the column is optional

`interface/metadata.schema.json` defines the column as **"take-off point elevation above mean sea level from a DEM, meters"** `[SPEC]`. So:

- **It is orthometric (mean sea level), not ellipsoidal.** `takeoff_datum: orthometric` (the default) is the specification, not a guess.
- **It was itself computed from a DEM.** If the organisers' DEM is Copernicus GLO-30, as is most likely, then `h_take − z(x)` reduces to
  `DEM(take-off point) − DEM(x)` on one surface, and the datum cancels exactly. Nothing to convert.
- Measured support `[MEASURED]`: d1's take-off is 4 m and GLO-30 has 5–15 m under its frames (N ≈ −69 m there, so an ellipsoidal 4 m would be
  ~65 m below the ground); dev2's is 191 m on every frame, against 182–214 m of GLO-30 under that flight.

`takeoff_datum: ellipsoid` exists only for benchmarks built on ellipsoidal heights: the HyTES rows were rendered by a pipeline that stored
absolute camera heights (GLO-30 minus their implied ground = +17…+30 m per site ≈ −N). Those rows are not organiser data, so they say nothing
about the contest.

**The risk that matters** `[SPEC]`: `alt_takeoff_pt_dem` is **not a required column**. `alt` is height above take-off, a *relative* number; the
DEM is an absolute surface. Subtracting them needs one absolute anchor, and `alt_takeoff_pt_dem` is that anchor.

**What happens without it** `[MEASURED 2026-11-30, `check3.txt`, 150 frames per set]`: the obvious substitute — take the take-off point at the
ground elevation of the search centre, `AGL(x) = alt + DEM(prior) − DEM(x)` — was tested and **is worse than doing nothing on all six real-error
sites**, because the prior is displaced up to 5 km and the relief across that distance is as large as the error we were trying to remove:

| site | `AGL = alt` (today) | prior-centre anchor |
|---|---|---|
| AlisoCanyonNHigh | 0.237 / 0.779 | **0.264 / 0.754** |
| GrandBlanco | 0.137 / 0.368 | **0.151 / 0.401** |
| LaPlata_a | 0.160 / 0.359 | **0.175 / 0.440** |
| LaPlata_b | 0.026 / 0.061 | **0.077 / 0.192** |
| NSanJacinto | 0.194 / 0.545 | **0.305 / 1.202** |
| TargetArea4 | 0.063 / 0.186 | **0.087 / 0.183** |

(median / p90 of |ln(AGL / agl_true)|; for reference the row datum gives 0.004–0.010 / 0.008–0.020.) The option is therefore **not shipped**.
On d1 it would move the height between 98 and 471 m for a 150 m `alt`.

**So if the evaluation rows do not carry `alt_takeoff_pt_dem`, the DEM path cannot run**, and the pipeline answers from `alt` exactly as it does
today. The only label-free way to recover the anchor would be the image's own scale: a matched homography reads ≈ true height / assumed height,
so one number per frame (`alt × s`) supplies the missing anchor. That is the old scale-recovery machinery, not something implemented here, and it
needs its own validation.

**Ask the organisers to confirm that `metadata.csv` includes `alt_takeoff_pt_dem`** (the dev sets have it: d1 = 4, dev2 = 191).

### `takeoff_datum: auto` — a safety net, not a solution `[MEASURED 2026-11-30]`

`auto` reads the take-off elevation both ways (as given, and as given − N) and keeps the orthometric reading unless that one cannot be a
surface height anywhere within 10 km of the prior while the converted one can (`nadirx/dem.py choose_takeoff_datum`, logged per frame in
`debug.takeoff_datum`).

Measured on 120 frames per set (`40_experiments/dem_integration_20261130/check2.txt`): it chose orthometric on **840 of 840** frames. The relief
over 10 km always exceeded |N| (e.g. 260–990 m at AlisoCanyon, |N| ≈ 34 m), so both readings fit and the convention wins. That is the right
answer for the organiser data (d1) and the wrong one for the HyTES benchmark (20–35 m off; `ellipsoid` there gives 0.004–0.011 median |ln| error
against 0.033–0.071 for orthometric).

So: **keep the default `orthometric`, do not rely on `auto` to discover an ellipsoidal convention** — it only fires on flat or coastal terrain
where one reading leaves the DEM range entirely. The decisive label-free test would be the image's own scale consistency (the matched homography
reads ≈ h_true / h_used; a wrong datum shifts it by N/height), which is not implemented here.

## Candidate-DEM coarse scale (`coarse_candidate_dem: lean`, default off)

The fine stage already re-cuts each candidate at the DEM height. This adds the same idea to the coarse search, where the
height sets the token scale and a wrong `alt` moves the whole footprint:

- the sweep runs at **one** scale (`hyp_scale [1.0]`) instead of the 0.93 / 1.0 / 1.07 grid;
- `Locator._scale_sweep` may then run **one more** sweep at the scale this frame's own row implies:
  `(alt + alt_takeoff_pt_dem - DEM(spot)) / alt`, with `spot` the reported/seed candidate;
- the predicted sweep runs on its own, so it must win on its own evidence; if it finds nothing, the reported answer and
  the first sweep stand (and the attempt is logged as `scale_attempt` with no `scale_prediction`);
- only this frame's row and the DEM are read. The hook is installed for the one coarse call and removed in `finally`, so
  nothing carries to the next frame.

Set `"coarse_candidate_dem": "lean"` in the arm (`tools/param/arms/g20_best_w_dem_lean.json` is `g20_best_w_dem` plus
that key). It needs a DEM **and** `alt_takeoff_pt_dem`; with either missing the engine logs a warning, keeps the stock
scale grid and predicts nothing. `coarse_candidate_dem_min_frac` (default 0.25) rejects a DEM height below that fraction
of `alt`. `sweep_polarity` must stay `all`; the arm is rejected at start-up otherwise.

`[DECISION 2026-12-03]` This is the research baseline (`lean_dem`), not the submitted configuration. `[MEASURED]` On the
paired laptop sets it reproduced the two-pass candidate-DEM arm on 376/376 frames, with median savings of 0.69 s (HyTES),
1.35 s (d1) and 0.70 s (dev2), and +49 / −4 / +5 points against the stock sweep. Source:
`20_repos/docs/structural-logs/ONE_SCALE.md` and the `AGENTS.md` entry "One predicted token scale". Not measured on Orin,
and not run as an end-to-end arm from this branch yet.

## Evidence

Checks and numbers: `40_experiments/dem_integration_20261130/` (`check1.txt`: datum and height agreement per site, no inference;
`RESULTS.md`: end-to-end paired arms). Not validated here: Orin timing / memory, `serve`, or the W adapter + DEM combination on CUDA.
