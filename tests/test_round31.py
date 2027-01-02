import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch


def test():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(TF_HOME=tmp, WORKERS="0")
        from test_cli29 import fixture
        from test_round27 import data

        fixture(Path(tmp))
        from tf29.train import batch
        from tf30.model import Flow30
        from tf31.probe import effect, predict, prefix
        from tf31.run import run, sources, summary
        from tf31.smoke import monitor

        class DS:
            def __init__(self):
                self.aux = {"sid": list(map(str, range(200)))}

            def __len__(self):
                return 200

        dl = SimpleNamespace(dataset=DS())
        one, keys = monitor(dl, True)
        assert (
            len(one.dataset) == 1 and len(keys) == 92 and keys == monitor(dl, False)[1]
        )
        torch.manual_seed(0)
        p = torch.randn(30, 6).softmax(-1).view(-1, 3, 2)
        a = torch.randn(30, 3, 1, 2)
        b = torch.randn(30, 1, 2, 2)
        assert effect(p, a + b)["delta"].max() < 1e-6
        u = torch.randn(30, 3, 2, 2)
        r = effect(p, u)
        assert (r["delta"] <= r["bound"] + 1e-6).all() and r["delta"].max() > 0.001
        nets = []
        for arm, path in sources(17).items():
            assert Path(tmp) in path.parents
            path.mkdir(parents=True)
            net = Flow30(arm, 32).eval()
            net.head27.record = False
            net.head27.test = "normal"
            torch.save(net.state_dict(), path / "head.pt")
            nets.append(net)
        result = run(17, "cpu", True)
        assert "state" in set(result.group) and len(summary([result] * 3)) > 0
        z = summary([result] * 3)
        assert set(z.loc[z.group == "confirmed_empty", "metric"]) == {
            "actors",
            "at_confirmation",
            "continuous_through",
            "old_before",
        }
        assert (
            z.loc[
                (z.group == "persist_risk5") & (z.metric == "continuous_plus5"), "mean"
            ].item()
            == 1
        )
        from tf31.blend import solve

        torch.testing.assert_close(
            solve(torch.eye(5), 3), torch.tensor([1 / 3, 1 / 3, 1 / 3, 0, 0])
        )
        import zipfile
        from unittest.mock import patch

        import pandas as pd

        from scripts import flow31
        from tf31.router import features, select

        keys = [format(i, "020x") for i in range(20)]
        xf = pd.DataFrame(
            {"m_x": range(20), "d_y": range(20), "r_z": range(20)}, index=keys
        )
        yf = pd.DataFrame(
            {"path_energy": range(-10, 10), "near_brier": 1.0}, index=keys
        )
        route = select(xf, yf)
        flipped = yf.copy()
        flipped.loc[route.fold == 0, "path_energy"] = 1000
        pd.testing.assert_frame_equal(
            route.loc[route.fold == 0, ["task_choice"]],
            select(xf, flipped).loc[route.fold == 0, ["task_choice"]],
        )
        flow31.ROOT.mkdir(parents=True, exist_ok=True)
        with patch.object(flow31, "done", return_value=True):
            for s in flow31.SEEDS:
                dest = flow31.ROOT / str(s)
                dest.mkdir(exist_ok=True)
                (dest / "done.json").write_text("{}")
                result.to_csv(dest / "scores.csv.gz", index=False)
                route.rename_axis("key").to_csv(dest / "selector.csv.gz")
            assert flow31.pack()
            with zipfile.ZipFile(
                Path(flow31.read(flow31.ROOT / "latest.json")["folder"])
                / "R31-probe.zip"
            ) as package:
                assert {"summary.csv", "value.csv"}.issubset(package.namelist())
        from tf31.value import ceiling

        test = ceiling([[3.0, -1.0], [-2.0, 4.0]])
        assert (
            test["gain_best_to_oracle"] == 0.75 and test["gain_shared_to_oracle"] == 0
        )
        raw = data()
        raw["q_series"] = torch.tensor([2, 3, 0, 1, 0]).expand(2, 31, 5).clone()
        raw["sid"] = ["x", "y"]

        def compute():
            b, _ = batch(nets[1], raw)
            return predict(*nets[:2], prefix(b), torch.Generator().manual_seed(80))

        f, x, v, g = compute()

        def routes():
            return features(prefix(batch(nets[1], raw)[0]), nets[0], nets[2])

        baseline = routes()
        raw["x"][:, 11:] = torch.randn_like(raw["x"][:, 11:]) * 20
        raw["q_series"][:, 11:] = -1
        raw["valid"][:, 11:] = False
        torch.testing.assert_close((f, x, v, g), compute(), rtol=0, atol=0)
        torch.testing.assert_close(baseline, routes(), rtol=0, atol=0)
        for t in f.values():
            torch.testing.assert_close(t.sum(-1), torch.ones_like(g).float())
        assert x["split_joint"].shape == x["split_prod"].shape == x["blind"].shape
        print(
            "PASS: prefix isolation, train-only readouts, identity simplex, covariance bound, holdout and report"
        )


if __name__ == "__main__":
    test()
