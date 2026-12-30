import torch
from tf27.model import Flow
from taskflow.model import rollout, train_loss

torch.set_num_threads(1)


def data(B=2, N=5):
    x = torch.zeros(B, 31, N, 6)
    x[..., 3] = 8
    x[..., 0] = torch.arange(31)[None, :, None] * 0.8 + torch.arange(N)[None, None] * 7
    x[:, :, 3:, 1] = 3.5
    seg = torch.tensor([[[-20.0, 0, 80, 0], [-20, 3.5, 80, 3.5], [20, -10, 20, 20]]]).expand(B, -1, -1)
    return dict(
        x=x,
        valid=torch.ones_like(x[..., 0], dtype=torch.bool),
        ids=torch.arange(N).expand(B, -1),
        size=torch.tensor([4.0, 2.0]).expand(B, N, -1),
        lanes=seg,
        lane_ids=torch.arange(3).expand(B, -1),
        lane_mask=torch.ones(B, 3, dtype=torch.bool),
        lane_s=torch.zeros(B, 3),
        conflicts=torch.tensor([[[20.0, 0.0]]]).expand(B, -1, -1),
        conflict_mask=torch.ones(B, 1, dtype=torch.bool),
        conflict_lane_ids=torch.tensor([[[0, 2]]]).expand(B, -1, -1),
    )


def mechanics():
    from tf27.resources import primitive, catalog, search
    from tf27.model import competing, changed_series
    from taskflow.physics import step
    from taskflow.features_v11 import geometry

    torch.manual_seed(140)
    b = data()
    x = b["x"][:, 10].clone()
    v = b["valid"][:, 10]
    x[..., 3] = torch.rand_like(x[..., 3]) * 2
    x[..., 4] = torch.rand_like(x[..., 4]) * 8 - 5
    x[..., 5] = torch.rand_like(x[..., 5]) * 0.1 - 0.05
    for count in [8, 32]:
        p, s, h, u = primitive(x, count)
        y = x.clone()
        for j in range(10):
            y = step(
                y, torch.stack([torch.full_like(y[..., 4], -4 if count == 8 else -5), x[..., 5]], -1)
            )
            torch.testing.assert_close(y[..., :2], p[:, :, 0, j], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(y[..., 3], s[:, :, 0, j], atol=2e-5, rtol=2e-5)
    x = b["x"][:, 10].clone()
    g = geometry(x, v, b)[1]
    c, m = catalog(x, v, b, g)
    target = x.new_tensor([8.0, 1.2, 0.0]).expand(*c.shape[:-1], 3)
    _, vis, d, _, ok = search(x, b, v, c, target)
    assert d.abs().max() < 2e-5 and vis.min() >= 0
    x[:, 0, 4] = -4
    _, _, d, _, _ = search(x, b, v, c, target)
    assert (d.abs().sum(-1) * m)[:, 1:].max() > 0
    s = torch.full((1, 2), -1e3)
    p = competing(s, torch.ones(1), torch.ones(1, dtype=torch.bool))
    assert p.tolist() == [[1.0, 0.0, 0.0]]
    p = competing(s, torch.ones(1), torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool))
    assert p.tolist() == [[0.0, 0.0, 1.0]]
    net = Flow("hybrid", 32).eval()
    with torch.no_grad():
        net.head27.end[-1].bias.fill_(80.0)
        b["rnd27"] = torch.full((2, 20, 5, 2), 0.99)
        b["eps27"] = torch.zeros(2, 20, 5, 11)
        rollout(net, b, 10, 6)
        ev = net.head27.events
        for i in range(1, 6):
            k, core, age, dwell, _ = ev[i]
            assert (k[:, 1:] == 2).all() and (age[:, 1:] == 0).all() and (dwell[:, 1:] == 0).all()
            assert (core[:, 1:] != ev[i - 1][1][:, 1:]).any(-1).all()
        net.head27.test = "noReset"
        rollout(net, b, 10, 6)
        ev = net.head27.events
        assert all((row[1] == ev[0][1]).all() and (row[-1] == ev[0][-1]).all() for row in ev[1:])
        assert ev[-1][2].min() > 0.49
    print("mechanics, causal clock, multiple interrupts, anchor retention OK")


if __name__ == "__main__":
    mechanics()
    if "--all" not in __import__("sys").argv:
        raise SystemExit
    b = data()
    from tf27.train import batch, check, evaluate
    from tf27.config import ARMS, trials
    from tf27.model import build, auxiliary
    from types import SimpleNamespace
    from tf23.model import build as root
    from tf25.model import build as base

    a = SimpleNamespace(hidden=32, ref="refresh", surface="maint", jerk=0.02)
    weights = base(a, "offset", root(a, "jointAdapter").state_dict()).state_dict()
    b["sid"] = ["t1", "t2"]
    b["q_series"] = torch.tensor([2, 3, 0, 5, 0]).expand(2, 31, 5)
    b["q_anchor"] = b["q_series"][:, 10]
    for arm in ARMS:
        print(arm, flush=True)
        net = build(a, arm, weights)
        d, q = batch(net, b)
        check(net, d, True)
        if arm != "strong":
            if isinstance(net, Flow):
                net.train()
            else:
                net.head27.train()
            loss, _ = train_loss(net, d, 10, 20, "measurement")
            if isinstance(net, Flow):
                loss += auxiliary(net.head27, q, d)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        for name in trials(arm, "val"):
            df = evaluate(net, [b], name, True)
            assert len(df) > 0
