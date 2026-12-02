"""Write the board's map config: the PARAM d1 config with every path moved to the bundle that tools/jetson/fetch_bundle.sh copied.

  python3 tools/jetson/make_board_config.py ~/geoloc_data      -> ~/geoloc_data/board_config.json

Fails (writes nothing) if a path the config names is missing from the bundle.
"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1]).expanduser().resolve()
cfg = json.loads((D / "param_config.json").read_text())
w = D / "weights"
vrt = D / "d1_pre/map.vrt"      # a store built from a VRT (teammate layout, raw mosaic at ../rawmap): use that map, as their run does
cfg.update(preprocess=str(D / "d1_pre"), map=str(vrt if vrt.exists() else D / "d1_pre/fine/reference_map/d1/ref.tif"), maplora=str(w / "ckpt.pt"),
           heads_dir=str(w / "stock_heads"), boq_ckpt=str(w / "boq_main.pt"), mega_ckpt=str(w / "megaloc_main.pt"),
           s250=str(w / "minima_loftr_ft_s250.ckpt"), minima_repo=str(w / "MINIMA"))
cfg.setdefault("preprocess_cfg", {})["fine_ref"] = str(D / "d1_pre/fine")
cfg["preprocess_cfg"]["workers"] = 4
missing = [k for k in ("preprocess", "map", "maplora", "heads_dir", "boq_ckpt", "mega_ckpt", "s250", "minima_repo") if not Path(cfg[k]).exists()]
if missing:
    sys.exit(f"missing in {D}: " + ", ".join(f"{k}={cfg[k]}" for k in missing))
left = [k for k, v in cfg.items() if isinstance(v, str) and v.startswith("/scratch/")]
if left:
    sys.exit(f"PARAM paths left in the config: {left}")
(D / "board_config.json").write_text(json.dumps(cfg, indent=1))
print("wrote", D / "board_config.json")
