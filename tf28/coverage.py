"""Offline 2D trajectory proxy, run once per split. No training access.
Denominator includes valid pairs with NO retrieved route. A candidate can
match by point proximity alone. This cannot validate lane identity or intent.
"""

import numpy as np
import pandas as pd
from taskflow.data import Scenes
from tf22.risk import key
from .config import D, R, OUT, digest, read, dump, code, SPLITS


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def crossings(x, y):
    # All moving, transverse segment intersections in the valid future.
    p, q = x[:-1, None, :2], y[None, :-1, :2]
    a, b = np.diff(x[:, :2], axis=0)[:, None], np.diff(y[:, :2], axis=0)[None]
    den = cross(a, b)
    length = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    ok = (length > 1e-6) & (np.abs(den) >= np.sin(np.deg2rad(20)) * length)
    divisor = np.where(ok, den, 1)
    r = cross(q - p, b) / divisor
    t = cross(q - p, a) / divisor
    i, j = np.where(ok & (r > 0) & (r <= 1) & (t > 0) & (t <= 1))
    dt = ((j + t[i, j]) - (i + r[i, j])) * 0.1
    return p[i, 0] + a[i, 0] * r[i, j, None], dt


def occupied(x, size, points):
    d = points[None] - x[:, None, :2]
    c, s = np.cos(x[:, 2:3]), np.sin(x[:, 2:3])
    return (abs(d[..., 0] * c + d[..., 1] * s) <= size[0] / 2 + 0.5) & (
        abs(-d[..., 0] * s + d[..., 1] * c) <= size[1] / 2 + 0.5
    )


def audit(x, y, size, r, h):
    # All proxy intersections independent of proposals. One per pair by
    # minimum absolute time difference. Reject preoccupied points separately.
    a, b = x[: h + 1], y[: h + 1]
    pts = r[r[:, 4] > 0, :2]
    e, f = occupied(a, size[0], pts), occupied(b, size[1], pts)
    ok = ~(e[0] | f[0])
    both = ok & e.any(0) & f.any(0)
    first_e = e.argmax(0)
    first_a = f.argmax(0)
    close = both & (abs(first_e - first_a) <= 20)
    out = dict(
        pairs=1,
        proposed=int(bool(len(pts))),
        slots=len(pts),
        initial=int((~ok).sum()),
        available=int(ok.any()),
        both_slots=int(both.sum()),
        both_pair=int(both.any()),
        near_entry=int(close.any()),
        ego_first=int((close & (first_e < first_a)).any()),
        actor_first=int((close & (first_a < first_e)).any()),
        tie=int((close & (first_a == first_e)).any()),
        proxy=0,
        near=0,
        near_clear=0,
        near_top1=0,
        near_hit=0,
        near_joint=0,
    )
    if (
        np.maximum(a[:, :2].min(0), b[:, :2].min(0)) > np.minimum(a[:, :2].max(0), b[:, :2].max(0))
    ).any():
        return out
    p, dt = crossings(a, b)
    if not len(dt):
        return out
    out["proxy"] = 1
    k = np.argmin(abs(dt))
    if abs(dt[k]) > 2:
        return out
    out["near"] = 1
    if occupied(a[:1], size[0], p[k : k + 1]).any() or occupied(b[:1], size[1], p[k : k + 1]).any():
        return out
    out["near_clear"] = 1
    hit = (np.linalg.norm(pts - p[k], axis=1) <= 3) & ok
    out.update(
        near_top1=int(bool(len(hit)) and hit[0]),
        near_hit=int(hit.any()),
        near_joint=int((hit & close).any()),
    )
    return out


def run():
    root = R / "round27_routes"
    ready = read(root / "ready.json")
    if ready["code"] != code(27):
        raise ValueError("stale V27 routes")
    totals = []
    logs = []
    for sp in ["train", *SPLITS]:
        path = root / (sp + ".npz")
        if digest(path) != ready["splits"][sp]["sha"]:
            raise ValueError(sp)
        ds = Scenes(D, sp)
        with np.load(path, allow_pickle=False) as d:
            sid, ids, r = d["sid"], d["ids"], d["route27"]
        assert len(ds) == len(sid)
        for i in range(len(ds)):
            row = ds[i]
            assert sid[i] == row["sid"] and np.array_equal(row["ids"], ids[i])
            x = row["x"][10:].astype(np.float64)
            v = row["valid"][10:]
            if len(x) < 81:
                raise ValueError("requires 91 frames")
            for h in [20, 40, 60, 80]:
                eligible = v[: h + 1].all(0)
                if not eligible[0]:
                    continue
                for j in np.flatnonzero(eligible[1:]) + 1:
                    result = audit(x[:, 0], x[:, j], row["size"][[0, j]], r[i, j], h)
                    totals.append(dict(split=sp, ticks=h, **result))
                    if result["proxy"] or result["proposed"]:
                        logs.append(dict(split=sp, ticks=h, key=key(row["sid"]), slot=j, **result))
        print(sp, len(ds), flush=True)
    t = pd.DataFrame(totals).groupby(["split", "ticks"]).sum().reset_index()
    t.to_csv(OUT / "coverage.csv", index=False)
    pd.DataFrame(logs).to_csv(OUT / "pairs.csv.gz", index=False)
    dump(
        OUT / "coverage.json",
        dict(
            code=code(28),
            ready=digest(root / "ready.json"),
            manifest=digest(D / "manifest.json"),
            files={f: digest(OUT / f) for f in ["coverage.csv", "pairs.csv.gz"]},
            population="32-slot panel, both tracks continuously valid, all eligible actor pairs in totals, logs for proposals or proxy hits only. 2D trajectory proxy only. Order flags may overlap.",
        ),
    )
    print(t.to_string(index=False))
