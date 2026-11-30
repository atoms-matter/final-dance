"""JSON contracts between pipeline stages, with light schema validation."""
import json
import os

Q_KEYS = ("image", "modality", "gt_lat", "gt_lon", "prior_lat", "prior_lon", "altitude_m", "heading_deg", "gsd_m", "region")
T_KEYS = ("image", "region", "lat_min", "lat_max", "lon_min", "lon_max")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def _check(d, keys, what):
    for k, v in d.items():
        miss = [x for x in keys if x not in v]
        if miss:
            raise ValueError(f"{what} {k}: missing keys {miss}")


def load_queries(path):
    q = load_json(path)
    _check(q, Q_KEYS, "query")
    for k, v in q.items():
        if v["modality"] not in ("EO", "IR"):
            raise ValueError(f"query {k}: modality must be EO or IR, got {v['modality']!r}")
    return q


def load_tiles(path):
    t = load_json(path)
    _check(t, T_KEYS, "tile")
    return t


def load_retrieval(path):
    r = load_json(path)
    for q, lst in r.items():
        for e in lst:
            if "tile" not in e or "score" not in e:
                raise ValueError(f"retrieval {q}: entries need 'tile' and 'score'")
    return r


def load_match(path):
    m = load_json(path)
    for q, lst in m.items():
        for e in lst:
            for k in ("tile", "inliers", "inlier_ratio", "H", "time_s"):
                if k not in e:
                    raise ValueError(f"match {q}: entry missing '{k}'")
    return m


def id_counter(existing, prefix, width):
    """Generator-style: returns a function giving fresh ids prefix+zero-padded number."""
    nums = [int(k[len(prefix):]) for k in existing if k.startswith(prefix) and k[len(prefix):].isdigit()]
    state = {"n": max(nums, default=0)}

    def new():
        state["n"] += 1
        return f"{prefix}{state['n']:0{width}d}"
    return new
