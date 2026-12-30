"""Exercise prefix sidecar, raw join, 80-step rollouts and linked reports on recorded data."""

import os, sys, tempfile, gzip, json
from pathlib import Path
import numpy as np
import torch


def run_packet(path):
    torch.manual_seed(11)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as d:
        os.environ["TF_HOME"] = d
        os.environ["TF_ROUTES"] = "1"
        from tf27.replay import parsed, sample
        from tf27.routes import generate
        from tf27.model import Flow
        from tf27.config import OUT, D, R, ARMS, SEEDS, trials
        from tf27.horizon import stress
        from tf27.train import evaluate
        from tf27.report import summarize
        from taskflow.data import Writer
        from taskflow.episodes15 import annotate

        writer = Writer(D)
        sids = []
        ids = []
        routes = []
        for j, line in enumerate(gzip.open(path)):
            if j not in (64, 71):
                continue
            scene = parsed(json.loads(line)["scenario"])
            b = sample(scene, 32, 512, 64)
            item = {k: v[0].numpy() for k, v in b.items() if k != "sid"}
            writer.add("val", dict(item, sid=np.array(scene.scenario_id)))
            sids.append(scene.scenario_id)
            ids.append(item["ids"])
            routes.append(generate(scene, ids[-1])[0])
            if len(sids) == 2:
                break
        writer.close({})
        root = R / "round27_routes"
        root.mkdir(parents=True)
        np.savez(root / "val.npz", sid=sids, ids=ids, route27=routes)
        b["q_route27"] = torch.from_numpy(routes[-1])[None]
        q = annotate(b)
        b.update(q_anchor=q["anchor"], q_series=q["series"])
        dirs = {}
        for arm in ARMS:
            net = Flow(arm, 32)
            h = stress(net, "val", False)
            assert len(h) == 8 and h.ticks.max() == 80
            tab = evaluate(net, [b], "normal", True)
            assert "route_pair" in tab.group.values
            root = OUT / arm
            root.mkdir(parents=True)
            h.to_csv(root / "horizon.csv.gz", index=False)
            for test in trials(arm, "val"):
                tab.to_csv(root / (test + ".csv.gz"), index=False)
            for seed in SEEDS:
                dirs["val", arm, seed] = root
        summarize(dirs, OUT)
        assert (OUT / "order.csv.gz").exists()
        print("linked 80-step stress, panel schema, 2 actual scenes OK (repeated test fixtures only)")


if __name__ == "__main__":
    run_packet(sys.argv[1])
