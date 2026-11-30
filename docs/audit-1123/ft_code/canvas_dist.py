"""Stage 5 prep: the matching-canvas sizes canvas fit gives on dev (to choose how to train at them).
Per frame: rendered query shape = uav_position.Preprocess rule (resize by native gsd / g, then the bounding box of the rotation by heading),
with g = the frame's logged matching gsd (exh logs), heading = yaw + 180; canvas = fit_canvas (multiples of 32, at least 640 x 480).
  canvas_dist.py TAG[,TAG]"""
import collections, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP


def shape(w, h, agl, heading, g, fx):
    scale = agl / fx / g                                  # = 2 agl tan(fov / 2) / w / g with fov from fx
    rw, rh = round(w * scale), round(h * scale)
    c, s = abs(math.cos(math.radians(heading))), abs(math.sin(math.radians(heading)))
    return int(rh * c + rw * s), int(rh * s + rw * c)    # (nh, nw) as Preprocess


def fit(qh, qw, mult=32):
    up = lambda v: -(-int(v) // mult) * mult
    return max(640, up(qw)), max(480, up(qh))


def group(s):
    return "tuav" if s.startswith("tuav") else ("P4" if s.startswith("P4") else "HyTES")


def main():
    tags = sys.argv[1].split(",")
    sets = sorted({f[:-12] for t in tags for f in os.listdir(RP.RES + "hif_p_" + t) if f.endswith("_exact.jsonl")})
    C = collections.defaultdict(list); A = collections.defaultdict(list)
    for s in sets:
        meta = RP.load_meta(s)
        for t in tags:
            if not os.path.exists(RP.RES + "hif_p_%s/%s_exact.jsonl" % (t, s)):
                continue
            for x in RP.frames(t, s):
                e = (x.get("debug") or {}).get("exh")
                if not e or not e.get("g"):
                    continue
                g1 = e["g"].get("1.0")                        # logged {mult: [gsd, [qh, qw]]}: the primary pass's rendered query shape
                if not g1:
                    continue
                qh, qw = g1[1]
                cw, ch = fit(qh, qw)
                C[group(s)].append((cw, ch)); A[group(s)].append(cw * ch / (640 * 480))
    for gname in ("tuav", "P4", "HyTES"):
        if not C[gname]:
            continue
        a = np.array(A[gname]); cnt = collections.Counter(C[gname])
        print("%-6s n=%4d area / 640x480: p10 %.2f p50 %.2f p90 %.2f max %.2f | share at 640x480 %.2f | top sizes %s" % (
            gname, len(a), *np.percentile(a, [10, 50, 90]), a.max(), cnt[(640, 480)] / len(a), cnt.most_common(5)))


if __name__ == "__main__":
    main()
