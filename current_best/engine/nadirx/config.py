import json
import os
from pathlib import Path

DEFAULTS = dict(
    seed=42,
    models="/data/models", preprocess="/data/preprocess", images="/data/dataset/images",
    finer_below_m=1000.0,
    flat_tau=4.13, flat_min_frac=0.926,
    corr_batch=8, drop_blank=1,
    looks_m=160.0,
    coarse_conf=0.1,
    answer_s=28.5, kill_after_s=10.0, startup_s=600.0,
    answer_grace_s=1.5,
    fine_verify_threads=3,
)

MODEL_FILES = dict(
    heads_dir=".",
    boq_ckpt="boq_main.pt", mega_ckpt="megaloc_main.pt",
    s250="minima_loftr_ft_s250.ckpt", minima_repo="MINIMA", torch_home="torch",
)

FINE = dict(
    crop_m=600, crop_gsd=0.5, crop_margin=1.0,
    adaptive_match_div=1.5, low_alt_m=150.0, low_alt_div=1.0, low_alt_floor=0.3, low_gsd_fine=True,
    fine_map_src="auto",
    geom_gate=[0.15, 15], rot_override=[100, 30],
    two_pass_min=10, two_pass_margin=1.5,
    revoke_weak=60, dem_min_frac=0.25,
)

FINE_OVER = {"loftr_thr", "accept_thr", "fallback_accept_thr", "early_exit", "topk", "fallback_ranks", "rot_turn_min_deg", "rot_roll_slope",
             "rot_guard_max_roll", "image_tilt_weight", "image_tilt_weight_frame", "image_tilt_quality_pct", "image_tilt_max_deg",
             "scale_consistency_max", "takeoff_elev_check_m", "dem_gate_m", "ambiguity_rho", "ambiguity_min_sigma", "z_rescue_pool",
             "z_rescue_accept", "z_rescue_mid_min_s", "z_rescue_late"} | set(FINE)

KEYS = set(DEFAULTS) | set(MODEL_FILES) | {"env", "fine_over", "coarse_photo_lora", "early_fine", "early_fine_stream", "last_answer_z",
                                          "rank1_fusion_below_z", "looks_top_z", "looks_dirs", "ready_wait_s", "s250_high"}

S250_SHA256 = "ea5c4b0541d8d364eee6210c29701f5fea194dd509487efc222cf492344a4c12"


def load(path=None):
    c = dict(DEFAULTS)
    path = path or os.environ.get("NADIRX_CONFIG")
    if path:
        c.update(json.load(open(path)))
    bad = sorted(set(c) - KEYS) + sorted(f"fine_over.{k}" for k in set(c.get("fine_over") or {}) - FINE_OVER)
    if bad:
        raise ValueError(f"unknown config keys: {', '.join(bad)}")
    return c


def model_path(c, name):
    p = Path(str(name))
    return str(p if p.is_absolute() or len(p.parts) > 1 else Path(c["models"]) / p)


def models(c):
    root = Path(c["models"])
    return {k: (model_path(c, c[k]) if c.get(k) else str(root / v)) for k, v in MODEL_FILES.items()}


def swap_base(c):
    return model_path(c, os.environ["NADIR_SWAP_BASE"])
