"""Checks tools/orin/check_desc.py (the board's start-up check for arms with BoQ / MegaLoc on) on a fake store.   python tests/check_desc_preflight.py

1. desc off (no_desc true, as the_chosen_one_w) passes with nothing on disk.
2. desc on: weights missing -> exit 3, each missing file named.
3. desc on, weights present, bank 256 built, 512 marked "skipped" (as older d1 stores) -> exit 3 naming 512.
4. desc on, both sides built -> passes, and the sides are the ones d1's heights need (256 and 512).
5. the_chosen_one_final (arm and submission config) has desc on."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "orin" / "check_desc.py"


def run(cfg, arm, meta):
    p = subprocess.run([sys.executable, str(TOOL), str(cfg), str(arm), str(meta)], capture_output=True, text=True)
    return p.returncode, p.stdout.strip()


def main():
    t = Path(tempfile.mkdtemp(prefix="desc_check_"))
    models, pre = t / "models", t / "pre"
    models.mkdir()
    (pre / "bank").mkdir(parents=True)
    cfg = t / "cfg.json"
    cfg.write_text(json.dumps({"models": str(models), "preprocess": str(pre)}))
    meta = t / "metadata.csv"     # d1-like heights 100-386 m, d1 camera
    rows = ["filename,alt,cam_fx,cam_fy,cam_cx,cam_cy"] + [f"f{i}.png,{h},200.27,200.20,158.88,131.69" for i, h in enumerate((100, 150, 220, 300, 386))]
    meta.write_text("\n".join(rows) + "\n")
    arm_off, arm_on = t / "off.json", t / "on.json"
    arm_off.write_text(json.dumps({"no_desc": True, "fine_over": {"accept_thr": 145}}))
    arm_on.write_text(json.dumps({"no_desc": False, "env": {"X": "1"}, "_comment": "x"}))

    rc, out = run(cfg, arm_off, meta)
    assert rc == 0 and out == "desc off", (rc, out)

    rc, out = run(cfg, arm_on, meta)
    assert rc == 3 and all(n in out for n in ("boq_main.pt", "megaloc_main.pt", "boq_head.pt", "megaloc_head.pt")), (rc, out)

    for n in ("boq_main.pt", "megaloc_main.pt", "boq_head.pt", "megaloc_head.pt"):
        (models / n).write_bytes(b"x")
    (pre / "bank" / "256").mkdir()
    (pre / "bank" / "256" / "meta.json").write_text("{}")
    (pre / "bank" / "256.done").write_text("ok")
    (pre / "bank" / "512").mkdir()
    (pre / "bank" / "512.done").write_text("skipped: no_desc arms never read banks")
    rc, out = run(cfg, arm_on, meta)
    assert rc == 3 and "512 (marked skipped)" in out and "weights missing" not in out and "256," not in out.split("not built")[0], (rc, out)

    (pre / "bank" / "512" / "meta.json").write_text("{}")
    (pre / "bank" / "512.done").write_text("ok")
    rc, out = run(cfg, arm_on, meta)
    assert rc == 0 and out.startswith("desc on:") and "[256, 512]" in out, (rc, out)

    for p in (ROOT / "tools" / "param" / "arms" / "the_chosen_one_final.json", ROOT / "configs" / "the_chosen_one_final.json"):
        assert json.load(open(p))["no_desc"] is False, p
    print("desc preflight ok")


if __name__ == "__main__":
    main()
