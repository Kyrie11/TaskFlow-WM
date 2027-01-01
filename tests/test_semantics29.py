"""Mechanics, causal inputs, identity fallback and fixed-weight matched controls."""

import torch
from test_round27 import data
from tf29.model import Flow29
from tf28.model import Flow28
from tf29.train import batch, rollout
from tf29.resources import group_features, opportunities, transition
from tf29.outcomes import footprint, change, physical_loss, timing_gain


def run():
    ramp = torch.tensor([0.0, 0.0, 0.5, 1.0]).view(1, 4, 1)
    obs = torch.tensor([0.0, 0.0, 1.0, 1.0]).view(1, 4, 1)
    assert timing_gain(ramp, obs).item() == 0
    assert timing_gain(obs, obs).item() == 0.0625
    assert timing_gain(obs, 2 * ramp - obs).item() < 0
    torch.manual_seed(929)
    b = data()
    b["x"][:, :, 1, 0] = b["x"][:, :, 0, 0] - 13
    b["x"][:, :, 0, 4] = -3
    b["q_series"] = torch.tensor([3, 1, 0, 5, 0]).expand(2, 31, 5).clone()
    b["q_anchor"] = b["q_series"][:, 10]
    x = b["x"][:, 10]
    front = b["q_anchor"]
    rear = front * 0
    f, r = group_features(x, b["size"], front, rear)
    v, e = opportunities(f, r)
    assert (v[..., :2] >= v[..., 1:3]).all() and (e[:, 1, 5] > 0).all()
    assert (e[:, 2:] == 0).all()
    f, r = group_features(x, b["size"], rear, front)
    assert (f[..., 6] == x[..., 3] / 20).all()
    z = torch.zeros(3)
    p = torch.zeros(3, 16)
    p[:, -1] = 1
    valid = torch.ones(3, dtype=torch.bool)
    switch = torch.tensor([False, False, True])
    slack = torch.tensor([1.0, -1.0, -1.0])
    q, done, fail = transition(p, slack, slack, switch, valid)
    assert done.tolist() == [1, 0, 0] and fail.tolist() == [0, 1, 0]
    assert (q[:2, 0] == 1).all() and q[2, 1] > 0.7
    q, _, fail = transition(p, slack, slack, switch, valid, True)
    assert not fail.any() and q[1, -1] == 1
    q, _, _ = transition(p, z, z, switch, ~valid)
    assert not q.any()
    bit = torch.tensor([False, True, False, True, True, True, False]).view(1, 1, 7, 1)
    assert change(bit, torch.tensor([[False]])).flatten().tolist() == [0, 0, 0, 0, 0, 1, 1]
    net = Flow29("physMix", 32)
    d, _ = batch(net, b)
    rollout(net, d, 10, 20)
    loss = physical_loss(net.head27, d)
    loss.backward()
    assert net.head27.pair.pressure[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        net.eval()
        base = rollout(net, d, 10, 20)["x"]
        h = net.head27.pressure_cdf
        assert not h[..., :2].any() and (h[..., 1:] >= h[..., :-1]).all()
        b["q_series"][:, 11:] = -1
        d2, _ = batch(net, b)
        torch.testing.assert_close(base, rollout(net, d2, 10, 20)["x"])
        # Early disappearance of measured original leader censors every hazard.
        d3 = dict(d, valid=d["valid"].clone(), eligible26=d["eligible26"].clone())
        d3["valid"][:, 11:, 0] = False
        d3["eligible26"][:, 2:] = False
        assert physical_loss(net.head27, d3) == 0
        for arm, ctrl, trial in [
            ("life", "window", "noLife"),
            ("delta", "window", "zeroDelta"),
            ("window", "joint", "noWindow"),
            ("physMix", "physRead", "laneGate"),
            ("bridge", "pairNow", "refresh"),
        ]:
            m = Flow29(arm, 32).eval()
            ref = Flow29(ctrl, 32).eval()
            ref.load_state_dict(m.state_dict())
            m.head27.test = trial
            torch.testing.assert_close(
                rollout(m, d, 10, 20)["x"], rollout(ref, d, 10, 20)["x"], rtol=0, atol=0
            )
        torch.manual_seed(123)
        a = Flow28("pairNow", 32).eval()
        torch.manual_seed(123)
        b29 = Flow29("pairNow", 32).eval()
        torch.testing.assert_close(
            rollout(a, d, 10, 20)["x"], rollout(b29, d, 10, 20)["x"], rtol=0, atol=0
        )
    print("PASS: censoring, deadline, completion, renewal, gradient, five cuts and pairNow parity")


if __name__ == "__main__":
    run()
