"""Every setting of the final pipeline in one place. A JSON file (--config, or $NADIRX_CONFIG) overrides any key; paths default to the
contest mounts (/data/models, /data/preprocess, /data/map). Values and their sources: the comments here and in configs/*.json; the decisions doc
these comments number (FINAL_PIPELINE_DECISIONS.md) is in MVP_Orin-final, not in this repo. Which values have a measured ground and which do
not: the 5 Dec audit (AUDIT/review/02_fd_main_preproc_coarse.md, 02_funny.md)."""
import json
import os
from pathlib import Path

DEFAULTS = dict(
    seed=42,
    # mounts
    models="/data/models", preprocess="/data/preprocess", map_dir="/data/map", images="/data/dataset/images",
    # coarse (decisions 4, 5, 12, Q1; T8)
    finer_level=True, finer_below_m=1000.0,       # closest + one finer level (floor L0) under 1000 m, closest only at and above (T12 may change it)
    flat_tau=4.13, flat_min_frac=0.926,           # flat-photo guard: share check only, blocks coarse-only answers
    # speed (orin_speed_ups; KERNELS.md). Same results: fp16-stored DINO weights (bit-identical under autocast on the GPU), batched correlation.
    half_weights=True, corr_batch=8,             # half_weights also covers the trained BoQ / MegaLoc photo side (run under autocast only)
    # Fused CFOG / structural kernels (cuda_ops; close to the torch code, not bit-identical): on. A/B on the A100 (r15b, 9 Nov): same answers
    # as the torch path on 80 of 80 frames (d1 + P4_test300 x 40; Q1 lists 75 of 80), MPS 5% d1 CFOG 2.66 -> 1.79 s. False = bit-exact full_v.
    # drop_blank (sparse DINO: leave blank canvas tokens out, keeping a ring of this many tokens; None = dense): on, ring 1. A/B on the A100
    # (r15c, 9 Nov, 120 frames per set): P4_test300 7.47 vs 7.25 points/frame (wrong 1 vs 2), d1 7.51 vs 7.53 (answered 96 vs 97); every
    # Q1 list changes. MPS 5%: tokens d1 1.63 -> 1.40 s, P4 0.82 -> 0.68 s. sweep_polarity (all | reported | yaw for the 18-version sweep,
    # yaw = 12 versions): off; r15b: yaw 7.35 vs 7.50 points/frame on d1, no time gain. (That r15b 'yaw' run predates the UnboundLocalError
    # the 'yaw' path had on main until the 5 Dec audit fix; it may have run another version of the code.)
    fused_kernels=True, drop_blank=1, sweep_polarity="all",
    merge_head_lora=False,                        # fold BoQ / MegaLoc's LoRA into their weights: fewer small matmuls, values move in the last bits
    # TensorRT (nadirx/trt.py): off until tests/check_trt.py passes on the board. Plans are built at start-up from <models>/onnx
    # (tools/export_onnx.py) into trt_cache. fp16 engines change values slightly, so they also need the accuracy A/B.
    trt=False, trt_parts=["dino", "desc", "minima_backbone", "minima_coarse"], trt_onnx=None, trt_cache=None, trt_opt_level=3,
    # trt_fp32: {part: "norm" or list of ONNX op names} = build that part's engine fp16 but pin those layers (LayerNorm, Softmax, Erf, ...)
    # to fp32 ("norm" = nadirx.trt.NORM_FP32). None = plain fp16. Needed for dino, whose plain fp16 engine failed the board fidelity check.
    trt_fp32=None,
    # answer rules (decision 10; the user, 9 Nov)
    last_answer_z=6.0,                            # on the sweep's z (Q1 rank 1). 9 Nov, user's choice after the truth-masked sweep (looks=top): 6 over 7 = +0.014 d1raw, +0.022 HN120raw, +0.001 held out; 6 vs 3 false accepts in 620 masked frames
    looks="top", looks_m=160.0,                   # 9 Nov looks test (results/LOOKS_REPORT.md): held out 0.599 -> 0.625 (p 0.005), wrong 7 -> 4, masked false accepts unchanged
    looks_top_z=None,                             # hybrid (IDEA-536): sweep z at or above it -> Q1 = rank 1 + its 4 looks only; None = off
    coarse_conf=0.1,                              # fixed confidence of coarse-only answers (not scored)
    # deadline (decision 7)
    answer_s=28.5, kill_after_s=10.0, startup_s=600.0,     # 5 Dec (user): worker clock 28.5 s (was 27.0)
    answer_grace_s=1.5,                           # 4 Dec: the RESULT waits up to this long past answer_s for the worker to finish, so a short overrun
                                                  # stays in its own frame instead of delaying the next one. 5 Dec (user): 28.5 + 1.5 = 30 s, the harness
                                                  # limit itself: an answer sent at that cap arrives after 30 s and counts as late (no_match)
    # fallback (decided 9 Nov): 86-version search after the main chain, no time gate; its spot is only the no_match guess until rescue passes
    veto_drops_coarse=False,                      # 5 Dec: True = a fine ambiguity refusal also withdraws the coarse last-answer match
    # audit 5 Dec fixes that change answers: each off = the code before the fix, for the A/B (AUDIT/review/02_funny.md). Untested on data.
    desc_cfog_heading="reported",                 # reported | sweep: BoQ / MegaLoc and CFOG / structural on the sweep's winning heading (dyaw)
    invert_photo_only=False,                      # inverted sweep versions flip only the photo's pixels (the blank border stays 0, as W was trained)
    crop_scale="defaults",                        # defaults (1.2075, the 86-version grid) | locator (the locator's own largest scale: 1.07 / 1.0)
    nms_round="floor",                            # floor (int(128 / s) cells: 65-311 m) | round (nearest cell count to 128 m)
    early_fine_skip_low_z=False,                  # no early-fine head start on sweep[0] when z < rank1_fusion_below_z (Q1 rank 1 is wRRF #1 then)
    # (also: fine_over ambiguity_rivals_ok, the fine veto's rivals must pass the gate; preprocess_cfg pca_fit first_batch | map_wide)
    fallback=False, rescue=False,                 # 4 Dec: 86-version search off: with rescue off its spot only filled an unscored no_match row
    fallback_min_s=0.5,                           # the fallback starts only with this many seconds left (one 86-version pass at low altitude takes several s on the NX)
    cfog_skip_z=None,                             # number: skip CFOG / structural when the token sweep's z is at least this (None = always run)
    desc_off=False,                               # True: skip BoQ / MegaLoc in coarse (empty lists, z 0), as the final pipeline runs on the board; no bank needed
    # abstention layer (MVP_Orin abstain/, docs/handoff/abstention-integration.md): off until a model fitted on this pipeline's own logs
    # passes the section 9 rules. abstain_model: path of its ev.json (None = off: answers exactly as without it). rescue (above) lets it
    # answer frames the engine and the last-answer rule leave unanswered; without rescue it can only veto. abstain_log: a JSONL path that
    # gets one training record per frame (works with the model off); turning either on also turns on fine's logging hook.
    abstain_model=None, abstain_log=None,
    # fine (best-ship 7337356 mvp.json, minus the dropped parts; ranks 6-30)
    fine_over={},
    # fine speed (nadirx/fine_speed.py): the query's CNN features once per canvas, and the RANSAC of window i while the GPU matches window i + 1.
    # Same windows, fits and answers (the cache may move LoFTR values in the last bits: CNN batch 1 + 1 instead of 2). fine_fused_match: LoFTR
    # coarse matching in the cuda_ops kernels (on, with fused_kernels). fine_verify_threads: the verify z calls (CPU) at once, same values (fine_bs
    # ir_engine.py, its one speed edit; 1 = as best-ship).
    # 5 Dec kernels (runsandexps/runs/2026-12-05_fine-kernel-opportunities): fine_cmatch_v2 = coarse matching v2 (cuda_ops/v2_cmatch.cu, log-domain
    # arg-max, no transposed copy); fine_tr_query_cache = the query's position encoding + first self-attention layer once per canvas (bit-exact);
    # fine_bb_fold = BatchNorm folded into the convolutions + channels_last for the coarse prefix (needs fine_skip_fpn; fp16 rounding moves).
    fine_cmatch_v2=False, fine_tr_query_cache=False, fine_bb_fold=False,
    fine_query_cache=True, fine_skip_fpn=False, fine_ransac_thread=False, fine_fused_match=True, fine_verify_threads=3,  # RANSAC thread: no gain at Orin size, and it
                                                                                                         # matches windows past an early exit (job 801821)
    # early fine (nadirx/fine.py FineChain.prefetch; runsandexps/runs/2026-12-04_early-fine-during-cfog): 0 = off. While CFOG runs, a thread prepares
    # the fine stage on the token search's rank 1 (= Q1's rank 1): 1 = fine record, query images, rank-1 crop read; 2 = also the rank-1 match into the
    # match cache (early_fine_stream: on its own CUDA stream). Same values as the pass computes; only the time moves.
    early_fine=0, early_fine_stream=True,
    fine_cuda_graph=True,                         # CUDA graphs of MINIMA's CNN and coarse transformer (fixed 480 x 640 windows). bench/fine_bench.py
                                                  # (r15a, 9 Nov): same fit on all rows; A100 1.26-1.55x, MPS 5% no loss (launch cost matters more on Orin's CPU)
    # speed_v2 (nadirx/speed_v2.py, docs/speed_v2/): new versions of each stage, NOT YET RUN ON A GPU. Defaults = the code above, unchanged.
    # Exact versions: v2_corr planar, v2_rerank fused, v2_cfog lean / lean_rank / lean_num, v2_loftr * (fp32), v2_verify torch / fused, v2_fine exact, v2_search exact, v2_dino trim.
    # Result-changing (need the real-data A/B): v2_corr planar_tf32 / half / half_bf16, v2_cfog ssd / ssd_zm / cascade* / lean_stride,
    # v2_loftr under fp16 autocast.
    v2_corr="bmm", v2_rerank="torch", v2_cfog="orig", v2_cfog_opts=None, v2_loftr="orig", v2_verify="cpu", v2_fine="orig", v2_search="orig", v2_dino="orig",
)

MODEL_FILES = dict(
    maplora="maplora_ckpt.pt",            # MVP_Orin token-search-final/ckpt.pt
    heads_dir=".",                        # boq_head.pt, megaloc_head.pt (stock heads: the bank is built with them)
    boq_ckpt="boq_main.pt", mega_ckpt="megaloc_main.pt",
    s250="minima_loftr_ft_s250.ckpt", minima_repo="MINIMA", torch_home="torch",
)
S250_SHA256 = "ea5c4b0541d8d364eee6210c29701f5fea194dd509487efc222cf492344a4c12"


# 5 Dec (user): the photometric check is called "z rescue" in the configs. The engine, its logs and older arms keep the "verify" names.
Z_RESCUE_KEYS = dict(z_rescue_accept="verify_accept", z_rescue_mid="verify_mid", z_rescue_mid_min_s="verify_mid_min_s",
                     z_rescue_clock_stop="verify_clock_stop", z_rescue_late="verify_late", z_rescue_end="verify_end",
                     z_rescue_reserve_s="verify_reserve_s", z_rescue_pool="verify_pool", z_rescue_gate_only="verify_gate_only",
                     z_rescue_far_pos="verify_far_pos", z_rescue_two_pass="verify_two_pass", veto_z_rescue="veto_verify")


def z_rescue_keys(over):
    """fine_over with the z rescue names translated to the engine's keys (a copy). Both names of one setting with different values: error."""
    out = dict(over or {})
    for new, old in Z_RESCUE_KEYS.items():
        if new in out:
            v = out.pop(new)
            if old in out and out[old] != v:
                raise ValueError(f"fine_over sets both {new}={v!r} and {old}={out[old]!r}")
            out[old] = v
    return out


def load(path=None):
    c = dict(DEFAULTS)
    path = path or os.environ.get("NADIRX_CONFIG")
    if path:
        c.update(json.load(open(path)))
    return c


def model_path(c, name):
    """A model file named in the config (1 Dec, portable arms): an absolute path or one with a folder is used as given; a bare file name
    (e.g. "cs250_d2ns_s1500.ckpt") is looked up in the models folder, so one arm runs on PARAM, the laptop and the Orin."""
    p = Path(str(name))
    return str(p if p.is_absolute() or len(p.parts) > 1 else Path(c["models"]) / p)


def models(c):
    """Absolute weight paths; a key given in the config (e.g. "boq_ckpt": "/x/y.pt", or a bare name inside models/) wins over models/<default name>."""
    root = Path(c["models"])
    return {k: (model_path(c, c[k]) if c.get(k) and str(c[k]).lower() != "none" else str(c.get(k) or (root / v))) for k, v in MODEL_FILES.items()}


SWAP_BASE_PARAM = "/scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt"   # fine_bs/scripts/match_minima.py's default for NADIR_SWAP_BASE


def swap_base(c):
    """The frozen s250 under an adapter checkpoint in the s250 slot (env NADIR_SWAP_BASE, read by match_minima.py), as an absolute path or None.
    Set: a bare name is looked up in the models folder. Unset: match_minima's PARAM default if it exists here, else models/<s250 name>."""
    v = os.environ.get("NADIR_SWAP_BASE")
    if v:
        return model_path(c, v)
    if os.path.exists(SWAP_BASE_PARAM):
        return None
    p = Path(c["models"]) / MODEL_FILES["s250"]
    return str(p) if p.exists() else None
