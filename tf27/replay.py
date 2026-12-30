"""Replay the crop and the actual online proposal. No future states used to construct candidates."""

import json, gzip, sys
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from taskflow.prepare import convert, rotate
from taskflow.features_v11 import geometry
from .resources import catalog


class Lane(NS):
    def HasField(self, k):
        return hasattr(self, k)


def parsed(s):
    tracks = []
    for t in s["tracks"]:
        states = [
            NS(
                **dict(
                    dict.fromkeys(
                        "center_x center_y heading velocity_x velocity_y length width valid".split(), 0
                    ),
                    **b,
                )
            )
            for b in t["states"]
        ]
        tracks.append(NS(states=states, id=t["id"], object_type=int(t["object_type"] == "TYPE_VEHICLE")))
    features = []
    for m in s["map_features"]:
        if "lane" in m:
            points = [NS(**dict(dict.fromkeys("xyz", 0), **p)) for p in m["lane"]["polyline"]]
            features.append(
                Lane(
                    id=int(m["id"]),
                    lane=NS(polyline=points, exit_lanes=list(map(int, m["lane"].get("exit_lanes", [])))),
                )
            )
    return NS(
        tracks=tracks,
        map_features=features,
        **{
            k: s[k]
            for k in ["scenario_id", "current_time_index", "timestamps_seconds", "sdc_track_index"]
        },
    )


def sample(s, n, m, k):
    item, err = convert(s, n, m, k, "agent")
    if err:
        raise ValueError(err)
    b = {k: torch.from_numpy(v)[None] for k, v in item.items() if k not in ("sid", "layout")}
    b["sid"] = [s.scenario_id]
    return b


def main(raw, blind, folder):
    torch.set_num_threads(2)
    folder = Path(folder)
    rows = []
    cases = pd.read_csv(folder / "cases.csv").set_index("key")
    for j, (line, truth, lab) in enumerate(
        zip(gzip.open(raw), open(blind), open(folder / "labels.ndjson"), strict=True)
    ):
        a = json.loads(line)
        r = json.loads(truth)
        label = json.loads(lab)
        assert (
            r["key"] == a["key"]
            and label["track"] == a["track"]
            and label["scenario_id"] == a["scenario_id"]
        )
        s = parsed(a["scenario"])
        e = s.tracks[s.sdc_track_index].states[10]
        pos = rotate(np.array([r.get("x", 0) - e.center_x, r.get("y", 0) - e.center_y]), e.heading)
        for n, m, k in [(32, 256, 32), (32, 512, 64), (48, 768, 96)]:
            try:
                b = sample(s, n, m, k)
            except ValueError as err:
                if str(err) != "unexpected_dt":
                    raise
                rows.append(
                    dict(row=j, group=cases.loc[a["key"], "group"], n=n, m=m, k=k, excluded=str(err))
                )
                continue
            x = b["x"][:, 10]
            v = b["valid"][:, 10]
            g = geometry(x, v, b)[1]
            cores, mask = catalog(x, v, b, g)
            idx = torch.where(b["ids"][0] == a["track"])[0]
            pts = b["conflicts"][0].numpy()
            d = np.linalg.norm(pts - pos, axis=-1)
            close = (d <= 3) & b["conflict_mask"][0].numpy()
            pair = b["conflict_lane_ids"][0].tolist()
            match = any(
                close[i] and any(z[:2] == p for z in label["acceptable"] or [])
                for i, p in enumerate(pair)
            )
            assigned = bool(len(idx) and mask[0, idx[0], -1])
            picked = int(cores[0, idx[0], -1, 4]) - 1 if assigned else -1
            correct = (
                assigned
                and close[picked]
                and any(z[:2] == pair[picked] for z in label["acceptable"] or [])
            )
            rows.append(
                dict(
                    row=j,
                    group=cases.loc[a["key"], "group"],
                    n=n,
                    m=m,
                    k=k,
                    kept=int(bool(len(idx))),
                    crop=int(close.any()),
                    pair=int(match),
                    proposed=int(assigned),
                    selected=int(correct),
                )
            )
    t = pd.DataFrame(rows)
    t.to_csv(folder / "crop.csv", index=False)
    print(t.groupby(["group", "m"])[["kept", "crop", "pair", "proposed", "selected"]].sum())


if __name__ == "__main__":
    main(*sys.argv[1:])
