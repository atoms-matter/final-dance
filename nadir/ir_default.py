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
TOPK = 5
CROP_M = 600
CROP_GSD = 0.5
EARLY_EXIT = 60
ACCEPT_THR = 35  # official scoring sweep (BEST_RESULT.md): 30 scores 0.006 higher with 3 more wrong answers of 800
FALLBACK_TRIGGER_THR = 35  # = ACCEPT_THR: a query the top-5 would not answer gets the fallback
FALLBACK_ACCEPT_THR = 35  # = ACCEPT_THR: under the official scoring (BEST_RESULT.md) 35 / 35 is 0.012 above 35 / 50, with 3 more wrong answers of 800
FALLBACK_RANKS = (6, 20)
QUERY_TIMEOUT_S = 30  # per query and stage (scripts/match_minima.py --query-timeout): longer = saved as no match, matcher restarted with --resume
CENTRE_FALLBACK = True  # a query the grid pass + the ranks 6-20 fallback leave unanswered (best valid candidate < ACCEPT_THR inliers) gets ranks 1-20 matched once more with ONE centred window per
# candidate (scripts/match_minima.py --window-policy center_only); same matcher, same threshold, an answer the grid passes gave is never changed (only unanswered queries are rerun)
CENTRE_RANKS = (1, 20)
POSITION = "camera_foot"  # camera_foot (= "camera") | pnp (planar PnP from the inliers, the camera-foot position if it has no pose) | centre. ./run --position. camera_foot: output = the UAV position (ground point under the image centre minus the camera ray offset, nadir/uav_position.py); "centre" = the old ground point
SCALE = "adaptive"  # "adaptive": the matching gsd = native gsd (height_agl / f_px) / ADAPTIVE_MATCH_DIV clipped to [CROP_GSD, 8] m/px, the retrieval gsd = native gsd clipped to [1, 8]; "fixed": CROP_GSD / 1 m
# for every query (the behaviour before the P4 port: ./run --scale fixed). Inactive for oblique frames. Footprints of 200-300 m (Thermal-UAV) stay at CROP_GSD, so only large footprints change
ADAPTIVE_MATCH_DIV = 1.5
DESC_WINDOW_M = 400.0  # adaptive only: the tile descriptors (256 m tiles) see the central DESC_WINDOW_M of the retrieval query
COARSE_CORR = 4  # retrieval correlation for large footprints: a query coarser than the 2 m / 4 m map features is correlated on the map pooled by min(COARSE_CORR, query gsd // feature gsd) (1 = off,
# the old behaviour; ./run --coarse-corr 1). Never active for 1 m queries (Thermal-UAV, oblique)
