"""Numbers and helpers every ranker shares."""
import hashlib
import math

PRIOR_M = 5000.0      # search radius around the given position (m)
HIT_M = 128.0         # two spots closer than this count as the same place (m)
BASE_MPP, RATIO = 0.5, 1.25   # zoom levels: BASE_MPP * RATIO ** level metres per pixel


def u01(key, salt=""):
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def nms_cells(s, mode="floor"):
    """Peak-separation half-width in score cells for cells s metres apart, aiming at HIT_M. "floor" (old): int(HIT_M / s), so 65-127 m at most
    levels (one cell = 65 m at L10, 311 m at L17); "round" (audit 5 Dec, cfg nms_round): the nearest whole number of cells to HIT_M."""
    return max(1, int(round(HIT_M / s)) if mode == "round" else int(HIT_M / s))


def level_of(gsd):
    """Zoom level for a photo's ground per pixel (m): 0.5 m/px x 1.25^level, nearest in log scale."""
    return max(0, round(math.log(max(gsd, BASE_MPP) / BASE_MPP) / math.log(RATIO)))


def mpp_of(level):
    return BASE_MPP * RATIO ** level

