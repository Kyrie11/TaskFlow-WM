from test_round27 import data
from test_cli29 import fixture
from pathlib import Path
import torch, os, tempfile, json, subprocess, sys
from tf29.train import batch, check
from tf30.train import evaluate
from tf30.model import Flow30, factor
from tf30.targets import objective, target
from tf30.config import ARMS, ADAPT, trials
from taskflow.model import rollout, train_loss
from tf29.model import Flow29
import pandas as pd


def test():
    torch.manual_seed(17)
    raw = data()
    raw["q_series"] = torch.tensor([2, 3, 0, 1, 0]).expand(2, 31, 5).clone()
    raw["q_series"][0, 13:, 1] = 0
    raw["q_series"][1, 15:, 2] = 4
    raw["q_series"][0, 15:, 3] = -1
    raw["q_anchor"] = raw["q_series"][:, 10]
    raw["sid"] = ["aa", "bb"]
    raw["valid"][0, 17:, 4] = False
    base = Flow29("latent", 32)
    old = Flow29("hybrid", 32)
    tabs = {}
    for arm in ARMS:
        print(arm, flush=True)
        net = Flow30(arm, 32)
        if arm in ADAPT:
            net.load_state_dict(base.state_dict(), strict=False)
            net.requires_grad_(False)
            net.head27.adapter.requires_grad_(True)
        elif arm == "unpriced":
            net.load_state_dict(old.state_dict())
        b, q = batch(net, raw)
        check(net, b, True)
        with torch.no_grad():
            if arm in ADAPT:
                torch.testing.assert_close(
                    rollout(net, b, 10, 20)["x"],
                    rollout(base.eval(), b, 10, 20)["x"],
                    rtol=0,
                    atol=0,
                )
            if arm == "unpriced":
                old.head27.test = "noPointerV"
                torch.testing.assert_close(
                    rollout(net, b, 10, 20)["x"],
                    rollout(old.eval(), b, 10, 20)["x"],
                    rtol=0,
                    atol=0,
                )
        if arm in ADAPT:
            net.train()
            motion, _ = train_loss(net, b, 10, 20, "measurement")
            h = net.head27
            a = objective(h, b, q)
            (motion + a).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            assert (
                h.adapter.control[-1].weight.grad.abs().sum() > 0
                and h.adapter.first[-1].weight.grad.abs().sum() > 0
            )
            assert h.adapter.pointer[-1].weight.grad.abs().sum() > 0
            ref, ptr, jt, _ = h.history30[0]
            torch.testing.assert_close(jt.sum((-2, -1)), torch.ones_like(ptr[..., 0]))
            torch.testing.assert_close(factor(jt).sum(-2), jt.sum(-2))
            torch.testing.assert_close(factor(jt).sum(-1), jt.sum(-1))
            assert not ptr[..., 1:].diagonal(dim1=1, dim2=2).any()
            assert not target(b, q, 0, ref)[2][0, 3]
            with torch.no_grad():
                h.adapter.control[-1].weight.normal_(std=0.05)
                check(net, b, False)
                refpath = rollout(net, b, 10, 20)["x"]
                clone = dict(raw, q_series=raw["q_series"].clone())
                clone["q_series"][:, 11:] = -1
                b2, _ = batch(net, clone)
                torch.testing.assert_close(refpath, rollout(net, b2, 10, 20)["x"], rtol=0, atol=0)
        for t in trials(arm, "val"):
            tab = evaluate(net, [raw], t, False)
            assert (tab.group == "state5").any()
            assert tab.loc[tab.group == "state5", "joint_mc"].notna().all()
            tabs[arm, t] = tab
    from tf30.report import summarize

    with tempfile.TemporaryDirectory() as w:
        root = Path(w)
        dirs = {}
        for (arm, t), tab in tabs.items():
            d = root / arm
            d.mkdir(exist_ok=True)
            tab.to_csv(d / (t + ".csv.gz"), index=False)
            for seed in (17, 29, 43):
                dirs["val", arm, seed] = d
        summarize(dirs, root)
        assert "joint factor" in set(pd.read_csv(root / "paired.csv.gz").contrast)
    print("PASS mechanics, gradients, prefix, paired report and interventions")


if __name__ == "__main__":
    test()
