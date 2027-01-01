"""Run against a synthetic filesystem, including immutable V29 sources."""

from test_cli29 import fixture
from tf29.model import Flow29
from tf30.config import trials
import torch, sys, os, json, tempfile, subprocess, hashlib, shutil
from pathlib import Path


def run():
    with tempfile.TemporaryDirectory() as x:
        home = Path(x)
        fixture(home)
        env = dict(
            os.environ,
            TF_HOME=x,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            BATCH="1",
            EVAL_BATCH="2",
        )
        for a in ["latent", "hybrid"]:
            d = home / "runs/round29/val" / (a + "_17")
            d.mkdir(parents=True)
            torch.save(Flow29(a, 32).state_dict(), d / "head.pt")
            (d / "done.json").write_text(json.dumps({"selected": 10}))
        for a, p in [
            ("latent", "val"),
            ("hybrid", "val"),
            ("unpriced", "val"),
            ("joint", "val"),
            ("joint", "test_id"),
            ("sample", "val"),
            ("sample", "test_ood"),
        ]:
            d = home / "runs/round30" / p / (a + "_17")
            d.mkdir(parents=True)
            subprocess.run(
                [sys.executable, "-u", "-m", "tf30.train", a, "17", p, str(d), "1", "--cpu-smoke"],
                check=True,
                env=env,
            )
            m = json.loads((d / "done.json").read_text())
            for k, v in m["files"].items():
                assert hashlib.sha256((d / k).read_bytes()).hexdigest() == v
            assert {k for k in m["files"] if k.endswith(".csv.gz")} == {
                k + ".csv.gz" for k in trials(a, p)
            }
        print("PASS: V30 CLI clones, optimization, reloads, file manifests")


if __name__ == "__main__":
    run()
