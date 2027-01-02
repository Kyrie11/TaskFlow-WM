import os
import tempfile
from pathlib import Path


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(TF_HOME=tmp, WORKERS="0", TRAIN_BATCH="2", PROBE_BATCH="2")
        import torch
        from test_cli29 import fixture

        from tf30.model import Flow30
        from tf32.train import run, src

        fixture(Path(tmp))
        torch.manual_seed(93)
        tabs = {}
        for arm, name in [("latent", "latent"), ("replay", "hybrid")]:
            d = src(arm, 17)
            assert Path(tmp) in d.parents
            d.mkdir(parents=True)
            torch.save(Flow30(name, 32).state_dict(), d / "head.pt")
        for arm in ("latent", "replay", "clock", "soft", "switch"):
            tabs[arm] = run("val", arm, 17, cpu_test=True)
        import json
        import zipfile
        from unittest.mock import patch

        import numpy as np
        import pandas as pd
        from test_round27 import data

        from scripts import flow32
        from taskflow.model import rollout
        from tf29.train import batch
        from tf31.probe import prefix
        from tf32.decision import score
        from tf32.model import ARMS, Net, auxiliary
        from tf32.report import summarize

        frames = {
            ("val", name, s): t
            for name, t in tabs.items()
            for s in ([17] if name == "clock" else [17, 29, 43])
        }
        sums = summarize(frames)
        assert "interaction" in set(sums["paired"].left)
        assert "soft:instant" in set(sums["paired"].right)
        assert not sums["identity"].empty
        ref = tabs["soft"].query("model=='soft:cv' and group=='state'")
        assert len(ref) and ref.vs_cv.abs().max() < 1e-6
        assert (
            sums["continuity"]
            .query("group=='persist_risk5' and metric=='continuous_plus5'")
            .actor_rate.item()
            == 1
        )
        raw = data()
        raw["q_series"] = torch.tensor([2, 3, 0, 1, 0]).expand(2, 31, 5).clone()
        raw["sid"] = ["a", "b"]
        refs = Flow30("latent", 32).eval().requires_grad_(False)
        det = Net("soft", 32).eval()
        b, q = batch(det, raw)
        x = prefix(b)
        zero = torch.zeros(2, 20, 2)
        for arm in ARMS:
            net = Net(arm, 32).eval()
            net.load_state_dict(refs.state_dict(), strict=False)
            # Compare inference with inference. Training enables the autograd
            # attention path as soon as a residual carries a gradient.
            with torch.no_grad():
                z0 = rollout(net, x, 10, 20, ego_actions=zero)
                torch.testing.assert_close(
                    z0["x"],
                    rollout(refs, x, 10, 20, ego_actions=zero)["x"],
                    rtol=0,
                    atol=0,
                )
            z = rollout(net, x, 10, 20, ego_actions=zero)
            torch.testing.assert_close(z["x"], z0["x"], rtol=1.0e-5, atol=2.0e-6)
            h = net.head27
            assert len(h.blocks) == 4
            for _, _, ptr, p, _, _, w in h.blocks:
                torch.testing.assert_close(ptr.sum(-1), torch.ones_like(w))
                torch.testing.assert_close(p.sum(-1), torch.ones_like(w))
                assert w.min() >= 0 and w.max() <= 1
            (auxiliary(h, b, q) + z["x"][..., :2].mean()).backward()
            assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in h.response.parameters()
            )
        with torch.no_grad():
            det.head27.response.control[-1].bias.fill_(0.3)
            x0 = rollout(det, b, 10, 20, ego_actions=zero)
            b["x"][:, 11:] = torch.randn_like(b["x"][:, 11:])
            b["valid"][:, 11:] = False
            x1 = rollout(det, b, 10, 20, ego_actions=zero)
            torch.testing.assert_close(x0["x"], x1["x"], rtol=0, atol=0)
        t = pd.DataFrame(
            {
                "episode": [0, 0, 0],
                "tick": 0,
                "action": ["A", "B", "C"],
                "supported": [1, 1, 0],
                "reference": [1.0, 2.0, np.nan],
                "pred": [2.0, 0.0, -1.0],
            }
        )
        assert score(t, ["pred"]).regret.item() == 1.0
        try:
            score(t.assign(reference=np.nan), ["pred"])
        except ValueError:
            pass
        else:
            raise AssertionError("missing references accepted")
        with patch.dict(os.environ, GPUS="0", JOBS="8"):
            assert flow32.flow30.gpuids() == ["0"]
        with patch.dict(os.environ, GPUS="0", JOBS="9"):
            try:
                flow32.flow30.gpuids()
            except ValueError:
                pass
            else:
                raise AssertionError("capacity")
        assert not flow32.pack()
        m = json.loads((flow32.ROOT / "latest.json").read_text())
        assert (
            m["missing"]
            and zipfile.ZipFile(Path(m["folder"]) / m["reports"][0]["name"]).testzip()
            is None
        )
        print(
            "PASS paired replay, train/eval, clock masks, gradients, prefix invariance, zero adapter, shared action support, partial pack, GPU cap"
        )


if __name__ == "__main__":
    main()
