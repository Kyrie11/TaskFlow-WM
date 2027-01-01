"""Run the real module in a subprocess on isolated, synthetic V29 shards."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from test_round27 import data
from tf29.config import ARMS, digest, trials

ROOT = Path(__file__).resolve().parents[1]


def fixture(home):
    root = home / "data/womd_v11_matched"
    index = home / "runs/index15"
    index.mkdir(parents=True)
    manifest = {"schema": 1, "splits": {}}
    for split in ("train", "val", "test_id", "test_ood"):
        shard = root / split / "000000"
        shard.mkdir(parents=True)
        raw = {k: v.numpy().copy() for k, v in data().items()}
        raw["sid"] = np.array([split + "0", split + "1"])
        # Actor 1 follows ego. Include an invalid slot and an observable exit.
        raw["x"][:, :, 1, 0] = raw["x"][:, :, 0, 0] - 9
        raw["x"][:, :, 0, 4] = -1
        raw["valid"][0, :, 4] = False
        for name, array in raw.items():
            np.save(shard / (name + ".npy"), array, allow_pickle=False)
        manifest["splits"][split] = [{"path": split + "/000000", "n": 2}]
        series = np.broadcast_to([3, 1, 0, 5, 0], (2, 31, 5)).copy().astype(np.int64)
        series[0, :, 3:] = [0, -1]
        series[1, 13:, 1] = 0
        np.savez_compressed(
            index / (split + ".npz"),
            sid=raw["sid"],
            ids=raw["ids"],
            series=series,
            anchor=series[:, 10],
            target=np.zeros((2, 5), np.int64),
            candidates=np.zeros((2, 5, 5), np.int64),
            speed=raw["x"][:, 10, :, 3],
        )
    (root / "manifest.json").write_text(json.dumps(manifest))
    (index / "cohort.json").write_text(json.dumps({"data_sha": digest(root / "manifest.json")}))
    parent = home / "runs/round22/matched/jobs/main/refresh-maint_17"
    parent.mkdir(parents=True)
    ids = sorted(hashlib.sha256(f"subset19|train{i}".encode()).hexdigest() for i in range(2))
    cfg = dict(
        seed=17,
        ref="refresh",
        batch=1,
        hidden=32,
        budget=100,
        train_ids_sha=hashlib.sha256("".join(ids).encode()).hexdigest(),
    )
    (parent / "config.json").write_text(json.dumps(cfg))


def launch(home, arm, phase):
    out = home / "runs/round29" / ("smoke" if phase == "val" else phase) / (arm + "_17")
    out.mkdir(parents=True)
    env = dict(os.environ, TF_HOME=str(home), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run(
        [sys.executable, "-u", "-m", "tf29.train", arm, "17", phase, str(out), "1", "--cpu-smoke"],
        cwd=ROOT,
        env=env,
        check=True,
    )
    done = json.loads((out / "done.json").read_text())
    assert (done["arm"], done["seed"], done["phase"], done["smoke"]) == (arm, 17, phase, True)
    tables = {t + ".csv.gz" for t in trials(arm, phase)}
    assert set(done["files"]) == tables | ({"head.pt"} if phase == "val" else set())
    for name, sha in done["files"].items():
        assert digest(out / name) == sha
    for name in tables:
        table = pd.read_csv(out / name)
        assert (table.group == "all").sum() == 2
        assert np.isfinite(table[["ade", "energy", "path_energy"]]).all().all()
    return out


def run(all_arms):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp).resolve()
        fixture(home)
        for arm in ARMS if all_arms else ["life", "physMix"]:
            print("CLI smoke", arm, flush=True)
            out = launch(home, arm, "val")
            if arm == "physMix":
                # Simulate the checkpoint location only inside the temporary directory.
                val = home / "runs/round29/val" / out.name
                val.mkdir(parents=True)
                shutil.copyfile(out / "head.pt", val / "head.pt")
                for phase in ("test_id", "test_ood"):
                    print("CLI reload", phase, flush=True)
                    launch(home, arm, phase)
    print("PASS V29 CLI, shards, training, evaluation, checkpoint reload, output hashes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    run(parser.parse_args().all)
