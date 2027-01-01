"""Check error visibility, resume and partial packaging without a GPU or real runs."""

import io
import os
import tempfile
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import flow30 as flow


def run():
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp).resolve()
        runs = home / "runs"
        out = runs / "round30"
        with (
            patch.dict(os.environ, TF_HOME=str(home), GPUS="0", JOBS="1"),
            patch.multiple(
                flow,
                R=runs,
                OUT=out,
                ARMS=["latent"],
                SEEDS=(17,),
            ),
        ):
            # Deliberately omit the parent config. The child must reach run() first.
            log = io.StringIO()
            with redirect_stdout(log):
                assert not flow.work(["val"], smoke=True)
            msg = log.getvalue()
            job = out / "smoke/latent_17"
            assert "FileNotFoundError" in msg and "config.json" in msg, msg
            assert str(job / "log.txt") in msg and "FAILED latent_17" in msg
            assert not flow.complete("val", "latent", 17, smoke=True)

            marker = out / "replication.json"
            flow.dump(
                marker,
                {
                    "arms": flow.REPLICATE,
                    "code": flow.code(30),
                    "batches": [flow.batch_size("joint"), flow.ev_batch()],
                },
            )
            assert flow.replication_requested()
            flow.dump(marker, {"arms": flow.REPLICATE, "code": "stale"})
            assert not flow.replication_requested()
            (runs / "round27_routes").mkdir()
            (runs / "round27_routes/ready.json").write_text("{}")
            (out / "coverage.json").write_text("{")
            assert not flow.pack()
            info = flow.read(out / "latest.json")
            assert info["expected"] == 1 and info["complete"] == 0 and info["partial"]
            assert info["phases"] == ["val"]
            with zipfile.ZipFile(Path(info["folder"]) / info["reports"][0]["name"]) as z:
                assert b"FileNotFoundError" in z.read("round30/smoke/latent_17/log.txt.tail")
    print("PASS V30 child traceback, replication marker and partial pack")


if __name__ == "__main__":
    run()
