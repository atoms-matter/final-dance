import math

PRIOR_M = 5000.0
HIT_M = 128.0
BASE_MPP, RATIO = 0.5, 1.25
NMS = dict(mode="floor")     # audit 5 Dec cfg nms_round, set once at start-up by nadirx.coarse.Coarse


def nms_cells(s):
    """Peak-separation half-width in cells for cells s metres apart, aiming at HIT_M. "floor" (old): int(HIT_M / s), so peaks end up 65-127 m
    apart depending on the cell size; "round": the nearest whole number of cells to HIT_M."""
    return max(1, int(round(HIT_M / s)) if NMS["mode"] == "round" else int(HIT_M / s))


def level_of(gsd):
    return max(0, round(math.log(max(gsd, BASE_MPP) / BASE_MPP) / math.log(RATIO)))


def mpp_of(level):
    return BASE_MPP * RATIO ** level
