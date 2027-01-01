"""Paired perturbation diagnostics under an identical requested continuation.
No counterfactual labels are constructed. In particular, do not optimize this statistic.
"""

import torch
from taskflow.model import rollout
from taskflow.physics import inverse_target, bounds
from .targets import joint_label
from taskflow.features_v11 import geometry


@torch.no_grad()
def compare(net, d, noise, B):
    x = d["x"][:, 10, 0]
    _, act, _, _ = inverse_target(d["x"][:, 10:16, 0], d["x"][:, 11:17, 0])
    lo, hi = bounds(x)
    first = act[:, 0, 0]
    center = first.clamp(lo[:, 0] + 0.1, hi[:, 0] - 0.1)

    def one(sign):
        u = act.clone()
        u[:, 0, 0] = center + sign * 0.1
        sim = rollout(net, d, 10, 6, noise=noise[:, :6], ego_actions=u)
        head = net.head27
        ref = head.obs[1]  # First time a change in ego state can be observed.
        end = sim["x"][:, -1]
        g = geometry(end, d["valid"][:, 10], d)[1]
        role = torch.where(g["front_mask"] & (g["front_gap"] <= 60), g["front_index"] + 1, 0)
        # Missing lanes cannot be used as evidence of pressure relief.
        known = g["lane_ok"] & (ref >= 0)
        code = joint_label(end, d["size"], ref, role)[0]
        forecast = head.history30[1][2] if hasattr(head, "history30") else None
        return sim, ref, known, code, forecast, torch.stack(head.reset, 1).sum(1)

    (x0, r0, m0, y0, p0, k0), (x1, r1, m1, y1, p1, k1) = one(-1), one(1)
    torch.testing.assert_close(x0["x"][:, 0, 1:], x1["x"][:, 0, 1:], atol=1e-5, rtol=1e-5)

    def avg(v):
        return v.unflatten(0, (-1, B)).float().mean(0)

    dv = x1["x"][:, -1, :, 3] - x0["x"][:, -1, :, 3]
    valid = m0 & m1 & (r0 == r1)
    count = avg(valid)

    def diff(a, b):
        return avg((a.float() - b.float()) * valid) / count.clamp_min(1e-8)

    sim = diff(y1 % 2, y0 % 2)
    vals = dict(
        branch_dv=avg(dv),
        branch_abs=avg(dv.abs()),
        branch_switch_abs=avg((k1 - k0).abs()),
        probe_coverage=count,
        probe_load=sim,
        probe_different=avg(valid & (y0 != y1)),
    )
    if p0 is not None:
        head = diff(p1[..., 1].sum(-1), p0[..., 1].sum(-1))
        vals.update(
            probe_head=head,
            probe_disagreement=(head - sim).abs(),
            probe_tv=avg((p1 - p0).abs().sum((-2, -1)) * 0.5 * valid) / count.clamp_min(1e-8),
        )
    return vals
