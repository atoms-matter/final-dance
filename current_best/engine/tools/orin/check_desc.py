"""Start-up check for a board run whose arm has BoQ / MegaLoc on (no_desc false), as main's Modal runner checks before a run
(tools/modal/w_modal.py _missing_bank): the photo-side weights and stock heads must be in the models folder, and every bank side the
set's frames use must be built (<preprocess>/bank/<side>/meta.json, and no <side>.done saying "skipped", which older d1 stores carry).
Without the bank every frame's coarse stage fails (nadirx/coarse.py Desc.similarity reads bank/<side>/meta.json).

  python3 tools/orin/check_desc.py CFG.json ARM.json METADATA.csv     (run by tools/orin/run_set.sh before the run)
  -> exit 0 and one line "desc off" / "desc on: ..." when nothing is missing; exit 3 and the list of what is missing otherwise.

Sides: the side nadirx uses is the one nearest the photo footprint (coarse/rankers/descriptors.py Descriptors.side_of). It is taken here
from the metadata height at x0.8, x1.0 and x1.25, so a frame near a side boundary asks for both sides."""
import csv
import json
import sys
from pathlib import Path

E = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(E), str(E / "fine_bs"), str(E / "fine_bs" / "scripts")]

from nadirx import config as C  # noqa: E402

SIDES = (256, 512, 1024, 2048, 4096)     # = coarse.rankers.descriptors.SIDES (not imported: that module loads torch)


def merged(cfg_path, arm_path):
    """The config as tools/run_local.py builds it: the arm merged over the config (env and comment dropped)."""
    cfg = C.load(cfg_path)
    arm = json.load(open(arm_path))
    arm.pop("_comment", None)
    arm.pop("env", None)
    if "fine_over" in arm:
        cfg["fine_over"] = {**cfg.get("fine_over", {}), **arm.pop("fine_over")}
    cfg.update(arm)
    return cfg


def uses_desc(cfg):
    """nadirx/coarse.py: Desc is built unless no_desc; desc_off (speed_v2 name) also skips it at run time."""
    return not cfg.get("no_desc") and not cfg.get("desc_off")


def sides_of(metadata):
    out = set()
    for r in csv.DictReader(open(metadata)):
        h, cx = float(r["alt"]), float(r["cam_cx"])
        fx = (float(r["cam_fx"]) + float(r["cam_fy"])) / 2
        for m in (0.8, 1.0, 1.25):
            out.add(min(SIDES, key=lambda s: abs(s - m * h * 2 * cx / fx)))
    return sorted(out)


def missing_bank(pre, sides):
    """Sides not fully built under pre/bank (as w_modal.py _missing_bank, but a missing .done marker alone is not counted)."""
    out = []
    for side in sides:
        d = Path(pre) / "bank" / str(side)
        done = Path(str(d) + ".done")
        skipped = done.exists() and done.read_text().startswith("skipped")
        if skipped or not (d / "meta.json").exists():
            out.append(f"{side}{' (marked skipped)' if skipped else ''}")
    return out


def check(cfg, metadata):
    """-> (ok, message)."""
    if not uses_desc(cfg):
        return True, "desc off"
    paths = C.models(cfg)
    heads = Path(paths["heads_dir"])
    need = [Path(paths["boq_ckpt"]), Path(paths["mega_ckpt"]), heads / "boq_head.pt", heads / "megaloc_head.pt"]
    gone = [str(p) for p in need if not p.exists()]
    sides = sides_of(metadata)
    bank = Path(cfg.get("bank_dir") or Path(cfg["preprocess"]) / "bank")
    miss = missing_bank(bank.parent, sides) if bank.name == "bank" else [str(s) for s in sides if not (bank / str(s) / "meta.json").exists()]
    if gone or miss:
        return False, ("desc on (no_desc false) but " + "; ".join(
            ([f"weights missing: {', '.join(gone)}"] if gone else []) +
            ([f"bank sides {', '.join(miss)} not built under {bank} (needed by this set: {sides}); build them with "
              f"python -m nadirx.preprocess --bank on, or run with no_desc true"] if miss else [])))
    return True, f"desc on: weights present, bank sides {sides} built under {bank}"


def main():
    cfg_path, arm_path, metadata = sys.argv[1:4]
    ok, msg = check(merged(cfg_path, arm_path), metadata)
    print(msg, flush=True)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
