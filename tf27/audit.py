"""Retrospective map audit. Never import the reference labels into training/inference."""

import sys, gzip, json, hashlib, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from .reference import trace
from taskflow.geometry_v13 import Registry
from tf21.footprint import support


def audit(raw, blind, candidate, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ref = [json.loads(l) for l in open(blind)]
    assert len({r["key"] for r in ref}) == len(ref)
    labels = []
    rows = []
    for i, (r, l) in enumerate(zip(ref, gzip.open(raw), strict=True)):
        a = json.loads(l)
        s = a["scenario"]
        assert (a["key"], a["track"], a["scenario_id"]) == (r["key"], r["track"], r["scenario_id"])
        assert hashlib.sha256(f"{a['scenario_id']}/{a['track']}".encode()).hexdigest() == a["key"]
        label = dict(
            scenario_id=a["scenario_id"],
            track=a["track"],
            acceptable=None,
            source="retrospective_directional_proxy",
        )
        labels.append(label)
        z = dict(row=i, key=a["key"], status=r["status"])
        rows.append(z)
        if r["status"] != "transverse":
            continue
        lanes = {}
        links = {}
        for m in s["map_features"]:
            if "lane" not in m:
                continue
            lid = int(m["id"])
            lanes[lid] = [[p.get(k, 0.0) for k in "xyz"] for p in m["lane"]["polyline"]]
            links[lid] = sorted(map(int, m["lane"].get("exit_lanes", [])))
        reg = Registry(lanes, links)
        e = s["tracks"][s["sdc_track_index"]]
        t = next(h for h in s["tracks"] if h["id"] == a["track"])

        def motion(t):
            tr = trace(t)
            h = t["states"][8]
            v = (
                np.linalg.norm(tr[0, :2] - [h.get("center_x", 0), h.get("center_y", 0)]) / 0.2
                if h.get("valid")
                else 0.0
            )
            return (
                np.c_[tr, [b["height"] for b in t["states"][10:]]],
                v,
                reg.expand_distance(reg.starts(tr[0, [0, 1, 3]]), max_paths=256)[0],
            )

        E, ve, P = motion(e)
        A, va, Q = motion(t)
        pt = np.array([r["x"], r["y"]])
        offset = support(E, A, [dict(point=pt)])[-1]
        z.update(
            angle=r["angle"],
            lag=r["lag"],
            first="ego" if r["te"] < r["ta"] else "actor",
            arc=r["arc"],
            offset=offset,
            ve=ve,
            va=va,
        )
        ids = []
        direct = []
        for x, y in itertools.product(r["he_lanes"], r["ha_lanes"]):
            if x == y or x not in reg.lanes or y not in reg.lanes:
                continue
            u, v = sorted([x, y])
            for m, (_, _, p) in enumerate(reg.intersections(u, v)):
                if np.linalg.norm(pt - p) <= 3:
                    ids.append((u, v, m))
                    direct.append((x, y))
        label["acceptable"] = sorted(set(ids)) or None
        z.update(pair_possible=int(bool(ids)), reachable=int(any(x in P and y in Q for x, y in direct)))
        base = reg.candidates(P, Q)
        reg.intersections.cache_clear()
        z["_private"] = (base, E, A, pt, direct)
    with open(out / "labels.ndjson", "w") as f:
        for r in labels:
            f.write(json.dumps(r) + "\n")
    cand = [json.loads(l) for l in gzip.open(candidate)]
    lookup = {c["key"]: c for c in cand}
    assert len(cand) == len(lookup) and lookup.keys() == {r["key"] for r in rows}
    for z, label in zip(rows, labels):
        c = lookup[z["key"]]
        assert (c["scenario_id"], c["track"]) == (label["scenario_id"], label["track"])
        z["group"] = c["stratum"]
        for method in ["map", "heading"]:
            z[method + "_n"] = len(c[method])
        if "_private" not in z:
            continue
        base, E, A, pt, direct = z.pop("_private")
        assert [tuple(w["id"]) for w in c["map"]] == list(base)
        for w, g in zip(c["map"], base.values()):
            np.testing.assert_allclose(w["point"], g["point"], rtol=0, atol=1e-4)
        for method in ["map", "heading"]:
            pts = c[method][:8]
            err = [np.linalg.norm(pt - w["point"]) for w in pts]
            rank = next((k + 1 for k, d in enumerate(err) if d <= 3), 0)
            for k in (1.5, 3, 5):
                z[f"{method}_hit{k}"] = int(any(d <= k for d in err))
            z[method + "_rank"] = rank
            z[method + "_footprint"], _, z[method + "_sync"], *_ = support(E, A, pts)
            reason = (
                "no_candidate"
                if not pts
                else "off_top8"
                if not rank
                else "not_first"
                if rank > 1
                else "slow"
                if min(z["ve"], z["va"]) <= 1
                else "tie"
            )
            if reason == "tie":
                dt = pts[0]["ego_s"] / z["ve"] - pts[0]["actor_s"] / z["va"]
                if abs(dt) > 0.1 and abs(z["offset"]) > 0.1:
                    reason = "agree" if dt * z["offset"] > 0 else "disagree"
            z[method + "_order"] = reason
        z["directed8"] = int(
            any(
                (v["ego_path"][-1], v["actor_path"][-1]) in direct
                and np.linalg.norm(v["point"] - pt) <= 3
                for v in list(base.values())[:8]
            )
        )
        z["rank_changed"] = int(z["map_rank"] != c["map_rank"])
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "cases.csv", index=False)
    print(tab.groupby("group").sum(numeric_only=True).T)
    print(tab.groupby(["group", "map_order"]).size())


if __name__ == "__main__":
    audit(*sys.argv[1:])
