import math

PRIOR_M = 5000.0
HIT_M = 128.0
BASE_MPP, RATIO = 0.5, 1.25


def level_of(gsd):
    return max(0, round(math.log(max(gsd, BASE_MPP) / BASE_MPP) / math.log(RATIO)))


def mpp_of(level):
    return BASE_MPP * RATIO ** level
