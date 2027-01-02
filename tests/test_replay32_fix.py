"""CPU by default. Add --cuda to check the installed GPU math kernels."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch


@torch.no_grad()
def parity(device, stress):
    from test_round27 import data

    from taskflow.model import rollout
    from tf30.model import Flow30
    from tf32.metrics import audit_paths
    from tf32.replay import Replay

    for i in range(stress):
        torch.manual_seed(i)
        B, N = [(1, 5), (3, 9), (7, 5), (4, 16), (2, 13), (8, 21)][i % 6]
        b = data(B, N)
        b["x"][..., 1] += torch.randn(B, 1, N) * 0.9
        b["x"][..., 0] += torch.randn(B, 1, N) * 3
        b["x"][..., 3] += torch.randn(B, 1, N) * 2
        b["rnd27"] = torch.rand(B, 20, N, 2)
        b["eps27"] = torch.randn(B, 20, N, 11)
        noise = (torch.randn(B, 20, N, 2) * 0.5).to(device)
        b = {k: v.to(device) for k, v in b.items()}
        net = Replay(32).to(device).eval()
        head = net.head27
        if i % 2:
            head.end[-1].bias.fill_(12.0)
        ref = Flow30("hybrid", 32).to(device).eval()
        ref.load_state_dict(net.state_dict())
        orig = net.record_choices(b, noise)
        torch.testing.assert_close(
            orig, rollout(ref, b, 10, 20, noise=noise)["x"], rtol=0, atol=0
        )
        ref.head27.test = "noReset"
        fixed = rollout(ref, b, 10, 20, noise=noise)["x"]
        for mode, target in (("none", fixed), ("both", orig)):
            head.test = mode
            result = rollout(net, b, 10, 20, noise=noise)["x"]
            torch.testing.assert_close(result, target, rtol=0, atol=0)
        if i == 1:
            assert any(e[0][:, 1:].ne(0).any() for e in head.tape[1:])
            # A corrupted tape must have a detectable effect. An implementation
            # that just calls normal/noReset for the controls would pass wrongly.
            head.tape = [head.tape[0]] + [
                (torch.zeros_like(k), head.tape[0][1]) for k, _ in head.tape[1:]
            ]
            altered = rollout(net, b, 10, 20, noise=noise)["x"]
            torch.testing.assert_close(altered, fixed, rtol=0, atol=0)
            assert (altered - orig).abs().max() > 1e-3
    base = torch.zeros(4, 20, 5, 6)
    for err in (0.02124, float("nan")):
        bad = base.clone()
        bad[3, 6, 2, 4] = err
        try:
            audit_paths(bad, base, "both", 0, ["scene1", "scene2"], set())
        except RuntimeError as exc:
            assert "first_bad_step=7" in str(exc) and "state=accel" in str(exc)
        else:
            raise AssertionError("invalid tape was accepted")
    print("PASS", device, stress, "exact paired rollouts and injected failures")


def cache(home):
    from scripts import flow32 as flow
    from tf30.config import code, digest, dump
    from tf32 import train

    pair = json.loads(Path(train.__file__).with_name("compat.json").read_text())
    assert code(32) == pair["patched"]
    assert not train.compatible(pair["original"], "unknown")
    assert home in flow.ROOT.parents
    train.INDEX.mkdir(parents=True)
    for p in flow.SPLITS:
        (train.INDEX / (p + ".npz")).write_bytes(b"index")

    def create(job, old=True):
        p, a, s = job
        d = train.path(*job)
        src = train.src(a, s)
        src.mkdir(parents=True, exist_ok=True)
        for name in ("head.pt", "done.json"):
            (src / name).write_bytes(b"source")
        d.mkdir(parents=True, exist_ok=True)
        stamp = train.stamp(*job)
        if old:
            stamp["code"] = pair["original"]
        files = {}
        for k in ["scenes.csv.gz"] + (
            ["adapter.pt"] if a in train.ARMS and p == "val" else []
        ):
            (d / k).write_bytes(b"test")
            files[k] = digest(d / k)
        meta = {"stamp": stamp, "files": files, "fidelity": 0.0}
        if not old:
            meta["fidelity_checks"] = {
                k: {"maximum": 0.0, "batches": 1} for k in ("none", "both")
            }
        dump(d / "done.json", meta)

    assert len(flow.base_jobs()) == 42
    missing = [("val", "replay", s) for s in (17, 43)]
    for j in flow.base_jobs():
        if j[0] != "probe" and j not in missing:
            create(j)
    calls = []

    def worker(cmd, **kwargs):
        assert cmd[-4:-1] == ["tf32.train", "val", "replay"]
        job = ("val", "replay", int(cmd[-1]))
        calls.append(job)
        create(job, old=False)

    with (
        patch.object(flow.probe, "done", return_value=True),
        patch.object(flow, "weights"),
        patch.object(flow, "pack", return_value=True),
        patch.object(flow.subprocess, "run", worker),
    ):
        assert sum(flow.valid(*j) for j in flow.base_jobs()) == 40
        assert flow.replay_plan(False) == missing
        assert flow.replay_plan(True) == flow.replay_jobs(["val"])
        assert flow.main("resume") and sorted(calls) == missing
        assert all(flow.valid(*j) for j in flow.base_jobs())
        assert flow.main("resume") and len(calls) == 2
        assert flow.main("replay") and calls[2:] == [("val", "replay", 29)]
        assert flow.main("replay") and len(calls) == 3
        assert list((flow.ROOT / "val").glob("replay_29.archive.*"))
        with patch.dict(os.environ, TRAIN_BATCH="64"):
            assert not train.complete("val", "soft", 17)
        path = train.path("val", "soft", 17)
        (path / "adapter.pt").write_bytes(b"tampered")
        try:
            flow.main("resume")
        except RuntimeError as exc:
            assert "No jobs started" in str(exc)
        else:
            raise AssertionError("corrupt artifact accepted")
    print(
        "PASS simulated 40/42 -> 42/42, uniform replay, repeated calls and cache rejection"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--stress", type=int, default=2)
    parser.add_argument("--medium", action="store_true")
    args = parser.parse_args()
    if args.stress < 2:
        parser.error("--stress must be at least 2")
    if args.medium:
        torch.set_float32_matmul_precision("medium")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(TF_HOME=tmp, GPUS="0", JOBS="1", TRAIN_BATCH="32")
        parity("cuda" if args.cuda else "cpu", args.stress)
        cache(Path(tmp))
