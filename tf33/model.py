"""Separate the slow speed reference from a fast clearance response.
All inferences use only the public prefix and current simulated state.
"""

import torch
from torch import nn

from tf28.model import Kernel28
from tf30.model import Flow30
from tf32.model import mlp

# Primary comparison: carry vs map. Spatial rediscovery is the memory-free rival.
ARMS = ("ctx", "ref", "map", "carry", "spatial", "fixed", "noRef", "risk")
MODES = ("normal", "dropFast", "dropRef", "dropCache", "half")


@torch.no_grad()
def pairs(x, size, valid):
    """[B,receiver,candidate]. Overlap uses projected vehicle width, not lane ID."""
    xy = x[..., :2]
    u = xy[:, None] - xy[:, :, None]
    h = x[..., 2, None]
    th = x[:, None, :, 2] - h
    cs = th.cos()
    si = th.sin().abs()
    along = u[..., 0] * h.cos() + u[..., 1] * h.sin()
    side = (-u[..., 0] * h.sin() + u[..., 1] * h.cos()).abs()
    gap = along - 0.5 * (
        size[:, :, None, 0] + cs.abs() * size[:, None, :, 0] + si * size[:, None, :, 1]
    )
    overlap = (
        0.5
        * (
            size[:, :, None, 1]
            + cs.abs() * size[:, None, :, 1]
            + si * size[:, None, :, 0]
        )
        - side
    )
    speed = x[..., 3, None]
    closing = speed - x[:, None, :, 3] * cs
    slack = gap - 2 - 1.2 * speed
    ok = valid[:, None] & valid[:, :, None] & (along > 0) & (gap < 60) & (cs > 0.9)
    # A zero weight cannot inject a control even if the lane role changes.
    w = (
        ((3 + 0.5 * closing.clamp(0, 15) - slack) / 6).clamp(0, 1)
        * overlap.clamp(0, 1)
        * ok
    )
    feat = torch.stack(
        [slack / 10, closing / 10, overlap / 2, x[:, None, :, 4].expand_as(w) / 5], -1
    ).clamp(-3, 3)
    return w, feat, ok, overlap, slack


def choose(w, f, now, old, rule):
    ids = torch.arange(1, w.shape[-1] + 1, device=w.device)
    if rule == "map":
        w = w * (ids == now[..., None])
    elif rule == "carry":
        w = w * ((ids == now[..., None]) | (ids == old[..., None]))
    elif rule != "spatial":
        raise ValueError(rule)
    g, j = w.max(-1)
    raw = f.gather(2, j[..., None, None].expand(*j.shape, 1, f.size(-1))).squeeze(2)
    return g, raw, torch.where(g > 0, j + 1, 0)


class Correction(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.mode = "normal"
        self.target = mlp(27, 1)
        self.renew = mlp(29, 1)
        self.base = mlp(28, 2)
        self.fast = mlp(31, 2)
        for block in (self.base, self.fast):
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)

    def forward(self, x, valid, b, c, m, now):
        if self.mode not in MODES:
            raise ValueError(self.mode)
        t = m["tick"]
        v = x[..., 3]
        ctx = torch.cat((c, x[..., 3:] / x.new_tensor([20.0, 4.0, 0.1])), -1)
        if t == 0:
            self.trace = []
            self.targets = []
            m["lastRole"] = now
            old = torch.zeros_like(now)
            age = old + 6
            for h in range(5, 10):
                j = b["past_front29"][:, h]
                use = (j > 0) & (j != now)
                old = torch.where(use, j, old)
                age = torch.where(use, 10 - h, age)
            m["previous"] = old
            m["age33"] = age
            m["delta33"] = torch.zeros_like(x[..., :2])
        prev = m["lastRole"]
        left = (prev > 0) & (prev != now)
        old = torch.where(left, prev, m["previous"])
        age = torch.where(left, 1, m["age33"] + int(t > 0))
        old = torch.where(
            (age <= 5)
            & (old != now)
            & (old > 0)
            & valid.gather(1, (old - 1).clamp_min(0)),
            old,
            0,
        )
        m.update(lastRole=now, previous=old, age33=age)
        if t % 5 == 0:
            proposal = (v + 3 * torch.tanh(self.target(ctx).squeeze(-1))).clamp_min(0)
            self.targets.append((t, proposal))
            if t:
                held = m["v33"]
                gate = torch.cat(
                    [
                        ctx,
                        torch.stack([(held - v) / 3, (proposal - held) / 3], -1).clamp(
                            -3, 3
                        ),
                    ],
                    -1,
                )
                rho = self.renew(gate).squeeze(-1).sigmoid()
                if self.arm == "fixed" or self.mode == "half":
                    rho = torch.full_like(rho, 0.5)
                m["v33"] = torch.lerp(held, proposal, rho)
            else:
                rho = torch.ones_like(v)
                m["v33"] = proposal
            m["rho33"] = rho
        err = ((m["v33"] - v) / 3).clamp(-2, 2)
        if self.arm in ("ctx", "noRef") or self.mode == "dropRef":
            err = err * 0
        slow = self.base(torch.cat([ctx, err[..., None]], -1)).tanh()
        if self.arm in ("ctx", "ref"):
            strength = torch.ones_like(v)
            f = torch.zeros_like(x[..., :4])
            j = old * 0
        else:
            rule = (
                "map"
                if self.arm == "map" or self.mode == "dropCache"
                else ("spatial" if self.arm == "spatial" else "carry")
            )
            w, f, *_ = pairs(x, b["size"], valid)
            strength, f, j = choose(w, f, now, old, rule)
        fast = self.fast(torch.cat([ctx, f], -1)).tanh() * strength[..., None]
        if self.mode == "dropFast":
            fast = fast * 0
        # Both paths get a fixed budget. The fast branch never shuts off the slow branch.
        desired = 0.06 * (slow + fast)
        delta = torch.lerp(m["delta33"], desired, 0.25)
        m["delta33"] = delta
        self.trace.append(
            torch.stack(
                [
                    strength,
                    (j > 0) & (j == old),
                    m["rho33"],
                    0.06 * slow.norm(dim=-1),
                    0.06 * fast.norm(dim=-1),
                ],
                -1,
            ).detach()
        )
        active = valid.clone()
        active[:, 0] = False
        return delta * active[..., None]


class Head(Kernel28):
    def __init__(self, arm):
        super().__init__("latent")
        self.response = Correction(arm)

    def forward(self, x, valid, b, g, c, base, m):
        raw = super().forward(x, valid, b, g, c, base, m)
        now = self.obs[-1] if m["tick"] else b["initial26"]
        return raw + self.response(x, valid, b, c, m, now)


class Net(Flow30):
    def __init__(self, arm, h):
        super().__init__("latent", h)
        self.head27 = Head(arm)
        self.requires_grad_(False)
        self.head27.response.requires_grad_(True)
