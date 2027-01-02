import os
import tempfile
from pathlib import Path


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(TF_HOME=tmp, WORKERS="0", TRAIN_BATCH="2")
        import numpy as np
        import torch
        from test_cli29 import fixture
        from test_round27 import data

        from taskflow.model import rollout
        from tf22.risk import gaps
        from tf29.train import batch
        from tf30.model import Flow30
        from tf31.probe import prefix
        from tf33.loss import loss, margins
        from tf33.model import ARMS, Net, choose, pairs
        from tf33.train import run, src

        fixture(Path(tmp))
        torch.manual_seed(33)
        d = src("latent", 17)
        assert Path(tmp) in d.parents
        d.mkdir(parents=True)
        orig = Flow30("latent", 32).eval()
        torch.save(orig.state_dict(), d / "head.pt")
        raw = data()
        raw["q_series"] = torch.tensor([2, 3, 0, 1, 0]).expand(2, 31, 5).clone()
        raw["sid"] = ["a", "b"]
        b, _q = batch(orig, raw)
        y = b["x"][:, 11:31]
        v = b["valid"][:, 10].clone()
        hyp = y + 0.15 * torch.randn_like(y)
        ref = gaps(y.numpy(), hyp.numpy(), b["size"].numpy()).min(1)
        np.testing.assert_allclose(
            margins(y, hyp[None], b["size"], v)[0].numpy(), ref, atol=2e-6
        )
        w, f, *_ = pairs(y[:, 0], b["size"], v)
        j = b["initial26"]
        z = j * 0
        assert (choose(w, f, z, j, "carry")[0][:, 0] > 0).all()
        assert (choose(w, f, z, j, "map")[0] == 0).all()
        assert (choose(w, f, z, z, "spatial")[2][:, 0] == 2).all()
        a = y.new_zeros(2, 20, 2)
        x = prefix(b)
        with torch.no_grad():
            base = rollout(orig, x, 10, 20, ego_actions=a)["x"]
        for k in ARMS:
            m = Net(k, 32).eval()
            m.load_state_dict(orig.state_dict(), strict=False)
            with torch.no_grad():
                torch.testing.assert_close(
                    rollout(m, x, 10, 20, ego_actions=a)["x"], base, atol=0, rtol=0
                )
            obj = loss(
                m, b, torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
            )
            assert obj.isfinite()
            obj.backward()
            assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
            assert m.head27.response.base[-1].weight.grad.abs().sum() > 0
            assert all(
                p.grad is None or p.grad.isfinite().all() for p in m.parameters()
            )
            if k == "carry":
                with torch.no_grad():
                    m.head27.response.fast[-1].bias.fill_(0.7)
                    m.head27.response.base[-1].bias.fill_(0.4)
                    pred = rollout(m, x, 10, 20, ego_actions=a)["x"]
                    altered = dict(b, x=b["x"].clone(), valid=b["valid"].clone())
                    altered["x"][:, 11:] = torch.randn_like(y)
                    altered["valid"][:, 11:] = False
                    torch.testing.assert_close(
                        pred,
                        rollout(m, altered, 10, 20, ego_actions=a)["x"],
                        atol=0,
                        rtol=0,
                    )
        print("PASS margin, anchor, identity, isolation, all arms and frozen gradients")
        result = {}
        for k in ("audit", "latent", "carry", "risk", "map"):
            result[k] = run("val", k, 17, cpu_test=True)
        import json
        from unittest.mock import patch

        import pandas as pd

        from scripts import flow33
        from tf33.report import summarize
        from tf33.train import ROOT

        # Repeat a fixture solely to exercise the three-seed report code.
        frames = {
            ("val", k, s): z
            for k, z in result.items()
            for s in ([17] if k == "audit" else [17, 29, 43])
        }
        acts = {
            ("val", k, s): pd.read_csv(
                ROOT / "synthetic" / "val" / (k + "_17") / "sensitivity.csv.gz"
            )
            for s in (17, 29, 43)
            for k in ("latent", "carry", "map", "risk")
        }
        report = summarize(frames, acts)
        assert (
            len(report["sensitivity"]) == 4
            and len(report["gates"]) >= 3
            and len(report["clock"])
        )
        assert len(flow33.plan()) == 30 and len(flow33.plan(True)) == 84
        with patch.dict(os.environ, GPUS="0", JOBS="8"):
            assert flow33.main("plan")
        with patch.dict(os.environ, GPUS="0", JOBS="9"):
            try:
                flow33.main("plan")
            except ValueError:
                pass
            else:
                raise AssertionError("capacity")
        assert not flow33.pack()
        info = json.loads((ROOT / "latest.json").read_text())
        assert (
            info["complete"] == 0 and len(info["missing"]) == 30 and not info["errors"]
        )
        print(
            "PASS CLI training, scoring, paired candidates, report, GPU cap, partial pack"
        )


if __name__ == "__main__":
    main()
