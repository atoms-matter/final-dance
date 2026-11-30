"""Add the camera record of nadir.thermal.camera_fields (native intrinsics, attitude, height_takeoff_m / height_agl_m) to Thermal-UAV query jsons, matched to the metadata row
by the stored ground-truth drone position (a development convenience: a real manifest carries the fields). Existing other keys are untouched.

  python scripts/add_query_camera.py benchmark_data/queries_ir.json benchmark_data/queries_ir_small.json ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nadir import io as nio
from nadir import thermal

META = "data/raw/thermal_uav"


def main():
    rows = {(round(r["lat"], 9), round(r["lon"], 9)): r for r in thermal.load_test(META)}
    for f in sys.argv[1:]:
        q = nio.load_json(f)
        for v in q.values():
            v.update(thermal.camera_fields(rows[(round(v["gt_lat"], 9), round(v["gt_lon"], 9))]))
        nio.save_json(q, f)
        print(f"{f}: {len(q)} queries")


if __name__ == "__main__":
    main()
