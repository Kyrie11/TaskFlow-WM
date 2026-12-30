"""Public front at birth, a time-indexed exit forecast, and a bounded contextual correction.
No future measurement is used in forward. Internal task marks are not supervised here.
"""

import torch
from torch import nn
from tf27.model import mlp
from tf21.model import event_targets


def read_pair(x, size, index):
    # index is 1-based, zero = open, negative = unknown. Keep initial actor
    # identity even after its projected longitudinal displacement changes sign.
    j = (index - 1).clamp_min(0)
    ids = torch.arange(len(x), device=x.device)[:, None]
    y = x[ids, j]
    L = size[ids, j, 0]
    h = x[..., 2]
    c, s = h.cos(), h.sin()
    dx, dy = (y[..., :2] - x[..., :2]).unbind(-1)
    theta = y[..., 2] - h
    gap = (
        dx * c
        + dy * s
        - 0.5 * (size[..., 0] + L * theta.cos().abs() + size[ids, j, 1] * theta.sin().abs())
    )
    dv = y[..., 3] * theta.cos() - x[..., 3]
    accel = y[..., 4] * theta.cos()
    slack = gap + dv - 2.0 - 1.4 * x[..., 3]
    # 1s tangent projection. Only the observed acceleration of an ego leader
    # changes between the visible and CV reference. No planner action is read.
    ego = (index == 1).float()
    # Compute the nonlinear slot using exactly the information available
    # after clipping in pairMem. Projected acceleration is a local proxy.
    bounded = slack.clamp(-60.0, 60.0)
    delta = ego * ((-bounded - 0.5 * accel.clamp(-16.0, 16.0)).relu() - (-bounded).relu())
    vals = torch.stack(
        [
            gap / 30,
            (-dx * s + dy * c) / 4,
            dv / 10,
            theta.sin(),
            theta.cos(),
            accel / 4,
            x[..., 3] / 20,
            x[..., 4] / 4,
            ego,
            (index > 0).float(),
            slack / 15,
            delta / 2,
        ],
        -1,
    )
    return vals.clamp(-4, 4) * (index > 0)[..., None]


class PairResponse(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = mlp(24, 12)
        self.rates = mlp(36, 38)
        self.control = mlp(36, 6)

    def forward(self, owner, x, b, c, now, t):
        test = owner.test
        arm = owner.variant
        old = b["initial26"]
        live = b["eligible26"]
        index = now if t and (arm == "pairNow" or test == "refresh") else old
        a = read_pair(x, b["size"], index)
        if arm == "pairCtx":
            a = self.projection(c).tanh()
        elif test == "noPair":
            a = a * 0
        else:
            sign = 0 if arm != "pairDelta" or test == "zeroDelta" else (-1 if test == "flipDelta" else 1)
            a = torch.cat([a[..., :-1], sign * a[..., -1:]], -1)
        f = torch.cat([c, a], -1)
        if not t:
            logits = self.rates(f).reshape(*old.shape, 19, 2) - 4.0
            # Earliest confirmed change at +3, using a 3-tick confirmation.
            cond = torch.cat([torch.zeros_like(logits[..., :1]), logits], -1).softmax(-1)
            cond = torch.cat(
                [
                    torch.zeros_like(cond[..., :2, :]) + cond.new_tensor([1.0, 0.0, 0.0]),
                    cond[..., 2:, :],
                ],
                -2,
            )
            survival = cond[..., 0].cumprod(-1)
            before = torch.cat([torch.ones_like(survival[..., :1]), survival[..., :-1]], -1)
            exit_cdf = (before[..., None] * cond[..., 1:]).cumsum(-2)
            owner.conditional = cond
            owner.forecast = torch.cat([survival[..., None], exit_cdf], -1)
        prob = owner.forecast[..., min(t, 18), :]
        if arm == "pairSingle":
            prob = prob * 0 + 1.0 / 3.0
        if test == "noMix":
            prob = prob * 0 + prob.new_tensor([1.0, 0.0, 0.0])
        # Expectation over observable states at the next boundary. Training and
        # rollout both use the forecast, never a teacher-forced future category.
        commands = self.control(f).reshape(*old.shape, 3, 2).tanh()
        correction = 0.15 * live[..., None] * (commands * prob[..., None]).sum(-2)
        if owner.record:
            if not t:
                owner.impact = []
            keep = 0.15 * live[..., None] * commands[..., 0, :]
            direct = correction * 0
            used = live & False
            if arm == "pairDelta":
                clean = torch.cat([f[..., :-1], f[..., -1:] * 0], -1)
                neutral = self.control(clean).reshape(*old.shape, 3, 2).tanh()
                direct = 0.15 * live[..., None] * ((commands - neutral) * prob[..., None]).sum(-2)
                used = live & (a[..., -1].abs() > 1e-4)
            owner.impact.append(
                torch.stack(
                    [
                        correction.abs().sum(-1),
                        (correction - keep).abs().sum(-1),
                        direct.abs().sum(-1),
                        used.float(),
                        live.float(),
                    ],
                    -1,
                )
            )
        return correction


def supervise(head, q, b):
    ev, risk, _ = event_targets(q, b, 19)
    y = (ev & risk).long() * (1 + (q["series"][:, 11:30] > 0).long())
    lp = head.conditional.transpose(1, 2).clamp_min(1e-9).log()
    loss = -lp.gather(-1, y[..., None]).squeeze(-1)
    return (risk * loss).sum() / risk.sum().clamp_min(1)
