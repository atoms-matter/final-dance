"""The default IR (Thermal-UAV) pipeline configuration, read by scripts/run_ir_pipeline.py (CLI flags override it).

retrieval   G flat (scripts/retrieve_g_flat.py): one weighted RRF (k = 60) of MegaLoc + shared-backbone VLAD (fp32, descriptor x2), CFOG 2 m, CFOG 4 m
            (scripts/cfog_rank.py) and the structural gradient ranker (scripts/structural_rank.py), on 256 m tiles; a prior (5 km) is optional, without one
            every tile of the map is a candidate. scripts/run_ir_default.py runs retrieval, crops, matching and the fallback end to end.
crops       the top TOPK tiles, a CROP_M square around each centre cut from ref.tif at CROP_GSD m/px (scripts/build_ir_crops.py)
matching    MINIMA-LoFTR in fp16, 640x480 windows; EARLY_EXIT inliers in one window end the candidate (scripts/match_minima.py)
accept      the homography must pass nadir.geo.homography_ok (local area scale at the query centre in 0.2-5, no flip, convex footprint, centre in the tile);
            a query is answered if its best candidate has >= ACCEPT_THR inliers
fallback    a query whose best top-TOPK candidate has fewer than FALLBACK_TRIGGER_THR inliers also gets ranks FALLBACK_RANKS matched; a fallback candidate
            only counts if it has >= FALLBACK_ACCEPT_THR inliers (scripts/adaptive_candidates.py)
"""
FP16 = True
MATCH_BATCH = 1  # >1: the windows of a crop go through MINIMA in chunks of this many pairs per forward pass (same results; windows past an early exit inside a chunk are wasted work)
CUDNN_BENCHMARK = False
TRT_BACKBONE = None  # path of a TensorRT engine of the MINIMA CNN backbone (scripts/trt_backbone.py; built per GPU / TensorRT version, rebuilt on the Orin by scripts/orin/rebuild_engines.sh); None = PyTorch
CROP_RULE = None  # None: the crop is CROP_M (pixels fixed under the adaptive scale); "tile_footprint": never larger than tile side + CROP_MARGIN x the query's long side (m), the smallest crop that holds the whole footprint for any centre inside the tile
CROP_MARGIN = 1.0
COMPILE = False  # torch.compile of the MINIMA LoFTR
TOPK = 5
CROP_M = 600
CROP_GSD = 0.5
EARLY_EXIT = 60
VERIFY_THREADS = 1  # orin_speed_ups: verify_z calls run at once on this many threads (same z values); nadirx sets 3 (nadirx/config.py fine_verify_threads)
ACCEPT_THR = 35  # official scoring sweep (BEST_RESULT.md): 30 scores 0.006 higher with 3 more wrong answers of 800
FALLBACK_TRIGGER_THR = 35  # = ACCEPT_THR: a query the top-5 would not answer gets the fallback
FALLBACK_ACCEPT_THR = 35  # = ACCEPT_THR: under the official scoring (BEST_RESULT.md) 35 / 35 is 0.012 above 35 / 50, with 3 more wrong answers of 800
FALLBACK_RANKS = (6, 20)
QUERY_TIMEOUT_S = 30  # per query and stage (scripts/match_minima.py --query-timeout): longer = saved as no match, matcher restarted with --resume
CENTRE_FALLBACK = True  # a query the grid pass + the ranks 6-20 fallback leave unanswered (best valid candidate < ACCEPT_THR inliers) gets ranks 1-20 matched once more with ONE centred window per
# candidate (scripts/match_minima.py --window-policy center_only); same matcher, same threshold, an answer the grid passes gave is never changed (only unanswered queries are rerun)
CENTRE_RANKS = (1, 20)
OBLIQUE = "b"  # attitude rectification ON (nadir/oblique.py): the query is rectified with its yaw / pitch / roll before matching and the position is the ray-corrected ground point (b), never the PnP (c). tests/test_default_config.py fails if this is switched off
OBLIQUE_CONVENTION = "ps"  # the revised-PS body attitude (pitch = roll = 0 nadir, image up = yaw + 180), as checked against the d1 satellite
POSITION = "camera_foot"  # camera_foot (= "camera") | pnp (planar PnP from the inliers, the camera-foot position if it has no pose) | centre. ./run --position. camera_foot: output = the UAV position (ground point under the image centre minus the camera ray offset, nadir/uav_position.py); "centre" = the old ground point
SCALE = "adaptive"  # "adaptive": the matching gsd = native gsd (height_agl / f_px) / ADAPTIVE_MATCH_DIV clipped to [CROP_GSD, 8] m/px, the retrieval gsd = native gsd clipped to [1, 8]; "fixed": CROP_GSD / 1 m
# for every query (the behaviour before the P4 port: ./run --scale fixed). Inactive for oblique frames. Footprints of 200-300 m (Thermal-UAV) stay at CROP_GSD, so only large footprints change
ADAPTIVE_MATCH_DIV = 1.5
DESC_WINDOW_M = 400.0  # adaptive only: the tile descriptors (256 m tiles) see the central DESC_WINDOW_M of the retrieval query
COARSE_CORR = 4  # retrieval correlation for large footprints: a query coarser than the 2 m / 4 m map features is correlated on the map pooled by min(COARSE_CORR, query gsd // feature gsd) (1 = off,
# the old behaviour; ./run --coarse-corr 1). Never active for 1 m queries (Thermal-UAV, oblique)
LOW_GSD_FINE = True  # the low-altitude rule as a gsd rule: a query whose native gsd / ADAPTIVE_MATCH_DIV is under CROP_GSD (the 0.5 m working map is too coarse for it) is matched at LOW_ALT_DIV / LOW_ALT_FLOOR on the native 0.3 m map (height < ~150 m at f = 200). Switched off by the engine when there is no finer map (FINE_MAP_SRC)
LOW_ALT_M = 0.0  # an altitude limit for the same rule (frames under this height_agl_m); 0 = off
LOW_ALT_DIV = 1.0  # matching gsd of those frames = native / div, clipped to [LOW_ALT_FLOOR, 8] m/px; 1.0 = the native gsd (oracle-100 test of 0.3 m crops: +0.018); ADAPTIVE_MATCH_DIV elsewhere
LOW_ALT_FLOOR = 0.3  # below CROP_GSD (0.5) the map must be finer than the 0.5 m working copy (a 0.3 m copy); such crops keep CROP_M metres (more pixels)
TWO_PASS = True  # a frame whose best candidate has TWO_PASS_MIN .. ACCEPT_THR - 1 inliers is matched once more on a tighter crop (TWO_PASS_MARGIN x its predicted footprint) cut around that homography
TWO_PASS_MIN = 10
TWO_PASS_MARGIN = 1.5
GATE_RELIEF_M = 0.0  # terrain relief (m) of the test region: the gate's scale tolerance is max(GEOM_GATE[0], GATE_RELIEF_M / height_agl_m); 0 = the fixed GEOM_GATE tolerance
GATE_SCALE_CHECK = False  # False = no homography-scale test in the gate (the rotation test stays). Measured win on branch dev-best (commit 39faad9): d1 0.838 -> 0.841, Thermal-UAV small 0.7005 -> 0.779, held-out 0.8525 -> 0.8675, no wrong answer removed by the test in 900 frames. Must stay False in the shipped default (tests/test_default_config.py)
GEOM_GATE = (0.30, 15.0)  # None (off) or (scale_tol, rot_deg), the scale tolerance is this config value ('--config' geom_gate [tol, deg]): 0.30 keeps correct answers when the height is off by 15 % (x0.85: 0.55 vs 0.03 at 0.15); a candidate a candidate whose homography scale is outside 1 +- scale_tol or whose rotation (both images are north-up at one gsd) is over rot_deg is not valid
CENTRE_ACCEPT_THR = None  # inlier threshold of the centre-only stage (None = FALLBACK_ACCEPT_THR)
FINE_MAP_SRC = "auto"  # the crops finer than CROP_GSD are read by window from the satellite tif named in <reference>/reference_map/<map_name>/ref.tif.json and stretched on the fly (no 0.3 m copy); None = no finer map
FINE_MAP_LIMITS = None  # (lo, hi) of that stretch when FINE_MAP_SRC is a path; "auto" takes them from the sidecar

SECOND_LOOKS = None  # e.g. ["map:g0.7", "map:inv"]: after a frame ends unanswered, repeat the stages on these photometric looks of the cached map crops ("qry:<f>" = of the query); None = off
SECOND_LOOK_STAGES = None  # stages a second look repeats, subset of ("top5", "fallback", "centre"); None = all three
SECOND_LOOK_WHEN = "end"  # "end" = after the whole normal chain, "early" = right after the top-5 pass, before the grid fallback

WEAK_DEFER = 0  # inliers: a top-5 accept below this still lets the grid fallback (ranks 6-20) run, and the highest-inlier candidate wins; 0 = off (first accept stands)
WEAK_DEFER_MARGIN = 0  # with weak_defer: a later candidate replaces the weak accept only if its inliers >= margin x the weak accept (e.g. 1.5); 0 = any higher count wins

VERIFY_ACCEPT = [20, 5, 1]  # [T, Z, m] (user decision 2026-11-02): a frame left unanswered is answered by its best photometrically verified candidate (>= T inliers, CFOG peak z >= Z and >= m above any tile > 600 m away); None = off. End-to-end: TH2 +0.050, TH +0.020, no new wrong / false accept (LOG 11:47)
REVOKE_WEAK = 60  # [B] shipped 2026-11-03 (user decision): a final no_match revokes an earlier emitted proposal with < REVOKE_WEAK inliers (the deadline runner used to keep it); None = off. Patch results/B_revoke_weak.patch
HEIGHT_MATCH = False  # True: the camera-foot ray offset (position step only; matching, gates, ground point untouched) is scaled by the height implied by the matched homography's scale over the given height_agl_m, clipped to [0.6, 1.6]. debug.answer.height_match logs both heights and positions either way. Port of dev-exp-wip 642cddb
SCALE_FALLBACK_SCAN = False  # research (default off; ./run --scale-fallback-scan): a frame that would end as no_match is run once more at the altitude scale the CFOG correlation scan (PSR) picks over the prior circle (or its runner-up if that is 1.0); needs a prior. Rectified (ps, scale adaptive) and nadir paths. Port of port-corr-check a08adb6
SCALE_FALLBACK_SCALES = [0.85, 1.0, 1.15]  # the factors of the given altitude the fallback scan tries
SCALE_FALLBACK_MIN_S = 12.0  # nothing starts (no scan, no retry) with fewer than this many seconds of the budget left
# off by default (each helps only d1-type frames and is neutral on Thermal-UAV held-out / small; see EXPERIMENTS.md); every one only acts on a frame the normal stages left unanswered
BORESIGHT_K = None  # (k_forward, k_right): a constant angular position bias, subtracted as k x height_agl in the image-up frame. Fitted on d1 (0.0127, -0.0185): airframe / mount specific, calibrate before use
GSD_RETRY = None  # e.g. [1.5]: the top-5 again with the matching gsd x 1.5 (query and crops regenerated)
DENSE_WINDOWS = None  # e.g. 2.0: the top-5 again with twice as many overlapping 640 x 480 windows per axis
RETRIEVAL_DEPTH = None  # None = 20; e.g. 50 with FALLBACK_RANKS (6, 50): the ranks beyond 20 are only matched for frames still unanswered, inside the time budget (the retrieval recall@50 is 0.02-0.035 above @20 on every set)
EARLY_STOP_INL = None  # e.g. 100: stop matching the top-5 once a valid candidate has this many inliers (offline emulation on held-out + small: same score, same wrong answers, 2.9-3.1 instead of 5 candidates per frame)
VTOK_GRID = None  # path of a token grid built by scripts/vtok.py (DINOv2-B block-9 value tokens, Apache-2.0): adds a retrieval member (weight VTOK_WEIGHT, default 2); None = off
VTOK_WEIGHT = 2
ROT_OVERRIDE = None  # [min_inliers, max_rot_deg], e.g. [100, 30]: a match with at least min_inliers may be rotated up to max_rot_deg instead of the geometry gate's rotation limit; None = off
EXTRA_DESC = None  # ported from best-ship: e.g. ["boq_dino"]; global descriptors added to the desc term (needs EXTRA_DESC_TILES = npz built by scripts/build_extra_desc.py, local clones + weights via NADIR_THIRD_PARTY); None = off
EXTRA_DESC_TILES = None

DEM_HEIGHT = None  # True (default off): the height above ground of each CANDIDATE tile = height_takeoff_m + takeoff_elev_m - GLO-30(tile centre) sets that candidate's matching scale (its map crop is cut at gsd x h_c / height_agl_m) and its geometry-gate altitude; needs REF/dem/glo30_window.{npy,json} (scripts/build_dem_crop.py)
TAKEOFF_ELEV_M = 0.0  # the take-off point's DEM elevation when the manifest row has no takeoff_elev_m (d1: alt_takeoff_pt_dem = 4 on every frame)
DEM_MIN_FRAC = 0.25  # floor of h_c as a fraction of height_takeoff_m (a candidate higher than the aircraft is impossible; it is matched at a bounded fine scale)
COARSE_FALLBACK = None  # {"z_min": 5.1, "dir": REF/coarse_store, "min_remaining": 4.0, "margin_m": 1500}: coarse-final value-token localiser answers a frame still unanswered after every other stage when its confidence z >= z_min (nadir/coarse_fallback.py); None = off
WHOLE_FRAME_ABOVE_M = None  # research (default off): for a frame at or above this height (e.g. 1000) skip the tile retrieval and take the candidate tiles from the whole-frame CFOG correlation over the 5 km prior circle (experiment H4; P4 >= 1000 m: 0.795 vs 0.786 / 0.800 baseline, 1 wrong -> 0, retrieval 1.2 s -> 0.11 s; P4 thermal is synthesised from the map, so the correlation is probably favoured). Needs a prior. Port of exp/overnight-1030 676daa5
