"""Run from repo root via PYTHONPATH=. python tests/test_round29.py."""

from test_round27 import data
import torch
import tempfile
from pathlib import Path
from tf29.model import Flow29
from tf29.train import batch, check, evaluate, train_loss, auxiliary, supervise, rollout
from tf29.config import ARMS, PAIR, trials, SEEDS
from tf27.model import Flow
from tf29.report import summarize
import pandas as pd


def run():
    torch.manual_seed(29)
    b = data()
    b["sid"] = ["t1", "t2"]
    b["q_series"] = torch.tensor([2, 3, 0, 1, 0]).expand(2, 31, 5).clone()
    b["q_series"][0, 11:, 1] = 0
    b["q_series"][1, 15:, 3] = 2
    b["q_anchor"] = b["q_series"][:, 10]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dirs = {}
        for a in ARMS:
            print(a, flush=True)
            net = Flow29(a, 32)
            h = net.head27
            d, q = batch(net, b)
            check(net, d, True)
            if a in ("hybrid", "context", "latent", "geometry"):
                original = Flow(a, 32).eval()
                original.load_state_dict(net.state_dict(), strict=True)
                db = dict(d, rnd27=torch.rand(2, 20, 5, 2), eps27=torch.randn(2, 20, 5, 11))
                torch.testing.assert_close(
                    rollout(net, db, 10, 20)["x"],
                    rollout(original, db, 10, 20)["x"],
                    rtol=0,
                    atol=0,
                )
            net.train()
            loss, _ = train_loss(net, d, 10, 20, "measurement")
            loss = loss + auxiliary(h, q, d)
            if a in PAIR:
                torch.testing.assert_close(h.forecast.sum(-1), torch.ones_like(h.forecast[..., 0]))
                assert (h.forecast[..., :2, 0] == 1).all()
                assert (h.forecast[..., 1:, 0] <= h.forecast[..., :-1, 0]).all()
                loss = loss + 0.1 * supervise(h, q, d)
            if a == "center":
                assert all((e[1][..., 0] == 0).all() and (e[0] == 0).all() for e in h.events[1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            if a in PAIR:
                for f in [h.pair.rates, h.pair.control]:
                    assert f[-1].weight.grad.abs().sum() > 0
            folder = root / a
            folder.mkdir()
            for t in trials(a, "val"):
                df = evaluate(net, [b], t, True)
                assert (df.group == "risk19").any()
                df.to_csv(folder / (t + ".csv.gz"), index=False)
            for seed in SEEDS:
                dirs["val", a, seed] = folder
        summarize(dirs, root)
        paired = pd.read_csv(root / "paired.csv.gz")
        assert {"pairNow pairMem", "pairNow clock", "life soft", "window joint"} <= set(
            paired.contrast
        )
        assert {"head_ibs", "path_energy", "mc_ibs", "phys_ibs"} <= set(paired.metric)
        timing = pd.read_csv(root / "timing.csv.gz")
        assert {"timing_gain", "phys_timing_gain"} == set(timing.metric)
        print("PASS", len(paired))


if __name__ == "__main__":
    run()
