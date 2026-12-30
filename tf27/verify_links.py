import sys, gzip, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from .replay import parsed, sample
from .routes import generate
from .resources import catalog
from taskflow.features_v11 import geometry
from taskflow.prepare import rotate


def run(raw, blind, folder):
    torch.set_num_threads(1)
    out = Path(folder)
    cases = pd.read_csv(out / "cases.csv")
    entries = []
    for i, (line, truth, label) in enumerate(
        zip(gzip.open(raw), open(blind), open(out / "labels.ndjson"), strict=True)
    ):
        a = json.loads(line)
        r = json.loads(truth)
        lab = json.loads(label)
        assert a["key"] == r["key"] == cases.loc[i, "key"] and lab["track"] == a["track"]
        s = parsed(a["scenario"])
        e = s.tracks[s.sdc_track_index].states[10]
        current = dict(row=i, group=cases.loc[i, "group"], status="ok")
        entries.append(current)
        try:
            b = sample(s, 32, 512, 64)
        except ValueError as err:
            if str(err) != "unexpected_dt":
                raise
            current["status"] = "dt"
            continue
        idx = torch.where(b["ids"][0] == a["track"])[0]
        if not len(idx):
            current["status"] = "not_kept"
            continue
        j = int(idx[0])
        ids = np.array([b["ids"][0, 0].item(), a["track"]])
        route, keys = generate(s, ids)
        b["route27"] = torch.zeros(1, 32, 8, 5)
        b["route27"][0, j] = torch.from_numpy(route[1])
        x = b["x"][:, 10]
        v = b["valid"][:, 10]
        g = geometry(x, v, b)[1]
        core, mask = catalog(x, v, b, g)
        mask = mask[0, j, -8:].numpy()
        current["offered"] = int(mask.any())
        if r["status"] != "transverse":
            continue
        pt = rotate(np.array([r["x"] - e.center_x, r["y"] - e.center_y]), e.heading)
        hits = np.linalg.norm(route[1, :, :2] - pt, axis=-1) <= 3
        directed = np.array(
            [
                list(k[:3]) in (lab["acceptable"] or [])
                and k[3] in r["he_lanes"]
                and k[4] in r["ha_lanes"]
                for k in keys[1]
            ]
        )
        current.update(
            hit8=int(any(hits & mask)),
            pair8=int(any(hits & mask & directed)),
            pair1=int((hits & mask & directed)[0]),
        )
    t = pd.DataFrame(entries)
    t.to_csv(out / "linked.csv", index=False)
    print(t.groupby(["group", "status"]).size())
    print(t.groupby("group").sum(numeric_only=True))


if __name__ == "__main__":
    run(*sys.argv[1:])
