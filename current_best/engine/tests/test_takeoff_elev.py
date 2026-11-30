"""audit 19 Nov: take-off elevation handling (missing vs 0 vs value) in the frame parser and the engine's usability rule."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ENG = os.path.dirname(HERE)
sys.path[:0] = [ENG, os.path.join(ENG, "fine_bs"), os.path.join(ENG, "fine_bs", "scripts")]
from nadirx.frame import parse
from nadir.ir_engine import takeoff_elev_usable

ROW = dict(filename="x.png", lat_sc="27", lon_sc="71", alt="300", yaw="0", pitch="0", roll="0", cam_fx="200", cam_fy="200", cam_cx="160", cam_cy="128",
           lat_gtruth="27", lon_gtruth="71")


def test_parser_marks_missing_column():
    for v in (None, "", "  "):
        r = dict(ROW) if v is None else dict(ROW, alt_takeoff_pt_dem=v)
        m = parse(r)
        assert m["alt_takeoff_pt_dem"] == 0.0 and m.get("_takeoff_missing") is True


def test_parser_keeps_value_and_zero():
    assert not parse(dict(ROW, alt_takeoff_pt_dem="191")).get("_takeoff_missing")
    m = parse(dict(ROW, alt_takeoff_pt_dem="0"))
    assert m["alt_takeoff_pt_dem"] == 0.0 and not m.get("_takeoff_missing")


def test_usable_rule():
    assert not takeoff_elev_usable(None) and not takeoff_elev_usable(None, 30)
    assert not takeoff_elev_usable(float("nan"), 30)
    assert not takeoff_elev_usable(0.0)            # legacy: 0 = missing without the check (lap_final5 unchanged)
    assert takeoff_elev_usable(0.0, 30.0)          # with the check, 0 is a real (coastal) value, vetted by the DEM range test
    assert takeoff_elev_usable(4.0) and takeoff_elev_usable(191.0, 30)


if __name__ == "__main__":
    test_parser_marks_missing_column(); test_parser_keeps_value_and_zero(); test_usable_rule(); print("ok")
