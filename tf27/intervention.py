"""Paired mechanical sensitivity diagnostics. No counterfactual labels or causal estimates."""

import torch
from taskflow.physics import inverse_target, bounds
from taskflow.model import rollout


@torch.no_grad()
def compare(net, d, noise, B):
    x = d["x"][:, 10, 0]
    _, act, _, _ = inverse_target(d["x"][:, 10:16, 0], d["x"][:, 11:17, 0])
    lo, hi = bounds(x)
    first = act[:, 0, 0]
    a = first.clamp(lo[:, 0] + 0.1, hi[:, 0] - 0.1)
    actions = []
    for direction in (-1, 1):
        u = act.clone()
        u[:, 0, 0] = a + direction * 0.1
        # Same requested later endpoints, feasible projection may change later applied actions.
        r = rollout(net, d, 10, 6, noise=noise[:, :6], ego_actions=u)
        head = net.head27
        count = torch.stack(head.reset, 1).sum(1)
        actions.append((r["x"], r["u"], count))
    (low, u0, r0), (high, u1, r1) = actions
    torch.testing.assert_close(high[:, 0, 1:], low[:, 0, 1:], atol=1e-5, rtol=1e-5)
    dv = high[:, -1, :, 3] - low[:, -1, :, 3]
    da = u1[:, 1, :, 0] - u0[:, 1, :, 0]
    avg = lambda m: m.view(-1, B, m.shape[-1]).mean(0)
    return dict(
        branch_dv=avg(dv),
        branch_abs=avg(dv.abs()),
        branch_da=avg(da),
        branch_switch=avg(r1 - r0),
        branch_switch_abs=avg((r1 - r0).abs()),
        branch_shift=avg((first - a).abs()[:, None].expand_as(dv)),
    )
