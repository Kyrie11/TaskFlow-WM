"""Optional prefix-only WOMD sidecar. Independent of training outcomes and review labels."""

import os, random, json, sys
from pathlib import Path
import numpy as np
from taskflow.prepare import rotate, records
from taskflow.geometry_v13 import Registry
from .config import D, INDEX, R, SPLITS, read, dump, digest, code

ROOT = R / "round27_routes"


def generate(s, ids):
    if s.current_time_index != 10 or s.tracks[s.sdc_track_index].id != ids[0]:
        raise ValueError("SDC mismatch")
    lanes = {}
    edges = {}
    for m in s.map_features:
        if m.HasField("lane"):
            lanes[m.id] = [(p.x, p.y, p.z) for p in m.lane.polyline]
            edges[m.id] = sorted(set(m.lane.exit_lanes))
    reg = Registry(lanes, edges)
    tracks = {t.id: t.states[10] for t in s.tracks}

    def point(k):
        h = tracks[int(k)]
        if not h.valid:
            raise ValueError("invalid prefix slot")
        return np.array([h.center_x, h.center_y, h.heading])

    def expand(h):
        return reg.expand_distance(reg.starts(h), limit=65, max_paths=256)[0]

    e = point(ids[0])
    P = expand(e)
    vals = np.zeros((len(ids), 8, 5), np.float32)
    keys = np.full((len(ids), 8, 5), -1, np.int64)
    for j, k in enumerate(ids):
        if not j or k < 0:
            continue
        q = point(k)
        if np.linalg.norm(q[:2] - e[:2]) > 100:
            continue
        for l, (key, v) in enumerate(list(reg.candidates(P, expand(q)).items())[:8]):
            vals[j, l] = [*rotate(v["point"] - e[:2], e[2]), v["ego_s"], v["actor_s"], 1]
            keys[j, l] = [*key, v["ego_path"][-1], v["actor_path"][-1]]
    reg.intersections.cache_clear()
    return vals, keys


def run():
    from waymo_open_dataset.protos import scenario_pb2

    manifest = read(D / "manifest.json")
    cfg = manifest["config"]
    root = Path(
        os.getenv(
            "WOMD_ROOT",
            "/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario",
        )
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    pending = {}
    arrays = {}
    for sp in ["train", *SPLITS]:
        with np.load(INDEX / (sp + ".npz"), allow_pickle=False) as z:
            sid, ids = z["sid"], z["ids"]
        arrays[sp] = dict(
            sid=sid,
            ids=ids,
            route27=np.zeros((*ids.shape, 8, 5), np.float32),
            keys=np.full((*ids.shape, 8, 5), -1, np.int64),
        )
        for i, k in enumerate(sid):
            if str(k) in pending:
                raise ValueError("duplicate index")
            pending[str(k)] = (sp, i)
    for source in ("training", "validation"):
        fs = sorted(
            f
            for f in root.rglob("*")
            if f.is_file()
            and ("tfrecord" in f.name or ".record" in f.name)
            and (source in f.name or source in f.parts)
            and "training_20s" not in str(f)
            and "interactive" not in str(f)
        )
        random.Random(cfg["seed"]).shuffle(fs)
        limit = manifest["counts"][source + "_raw"]
        n = 0
        for f in fs:
            for record in records(f):
                if n >= limit:
                    break
                n += 1
                s = scenario_pb2.Scenario()
                s.ParseFromString(record)
                if s.scenario_id not in pending:
                    continue
                sp, i = pending.pop(s.scenario_id)
                a = arrays[sp]
                a["route27"][i], a["keys"][i] = generate(s, a["ids"][i])
                if len(pending) % 200 == 0:
                    print("remaining", len(pending), flush=True)
            if n >= limit:
                break
    if pending:
        raise ValueError(f"{len(pending)} missing. Check WOMD_ROOT, file order and manifest")
    status = {}
    for sp, a in arrays.items():
        file = ROOT / (sp + ".npz")
        tmp = ROOT / (sp + ".tmp.npz")
        np.savez_compressed(tmp, **a)
        tmp.replace(file)
        status[sp] = dict(
            sha=digest(file), scenes=len(a["sid"]), proposals=int(a["route27"][..., 4].sum())
        )
    dump(ROOT / "ready.json", dict(code=code(27), splits=status))


def attach(loader, sp):
    p = ROOT / (sp + ".npz")
    info = read(ROOT / "ready.json")
    if info["code"] != code(27) or info["splits"][sp]["sha"] != digest(p):
        raise ValueError("stale route cache")
    a = loader.dataset.aux
    with np.load(p, allow_pickle=False) as d:
        for k in ("ids", "sid"):
            if not np.array_equal(a[k], d[k]):
                raise ValueError("route join " + k)
        a["route27"] = d["route27"]


if __name__ == "__main__":
    run()
