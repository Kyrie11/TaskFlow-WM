"""Visible role and clearance pressure can change independently.
The old vehicle may remain relevant even after the map selects a new one.
All scores are prefix/rollout functions. Future supervision lives in targets.py.
"""

import torch
from torch import nn
from tf27.model import WorldModel, mlp, draw
from tf28.model import Flow28, Kernel28
from tf28.pair import read_pair
from tf29.model import cumulative, compatible
from tf29.resources import group_features, opportunities
from taskflow.features_v11 import geometry
from .config import ADAPT


def projected_roles(x, b, ref):
    # Prefix-only probe. No logged action or measurement after t0.
    out = []
    for sec in (0.5, 1.0, 1.5, 1.9):
        xy = x[..., :2] + sec * x[..., 3:4] * torch.stack((x[..., 2].cos(), x[..., 2].sin()), -1)
        g = geometry(torch.cat((xy, x[..., 2:]), -1), b["valid"][:, 10], b)[1]
        role = torch.where(g["front_mask"] & (g["front_gap"] <= 60), g["front_index"] + 1, 0)
        out.extend(
            [(role == 0) & g["lane_ok"], (role > 0) & (role != ref) & g["lane_ok"], ~g["lane_ok"]]
        )
    return torch.stack(out, -1).to(x)


def factor(p):
    # Preserve both marginals. Remove only within-step dependence.
    return p.sum(-1, keepdim=True) * p.sum(-2, keepdim=True)


def successor_features(x, valid, current):
    n = x.shape[1]
    d = x[:, None, :, :2] - x[:, :, None, :2]
    h = x[:, :, None, 2]
    dx, dy = d.unbind(-1)
    ss, cc = h.sin(), h.cos()
    phi = x[:, None, :, 2] - h
    j = torch.arange(n, device=x.device)
    m = valid[:, None, :] & (~torch.eye(n, dtype=torch.bool, device=x.device))[None]
    z = torch.stack(
        [
            (dx * cc + dy * ss) / 30,
            (-dx * ss + dy * cc) / 4,
            (x[:, None, :, 3] * phi.cos() - x[:, :, None, 3]) / 10,
            x[:, None, :, 3] * phi.sin() / 5,
            phi.cos(),
            (current[..., None] == j + 1).to(x),
            (j == 0).expand_as(dx).to(x),
        ],
        -1,
    )
    return z.clamp(-4, 4), m


class Handoff(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.encoder = mlp(24 + 11 + 5 + 7 + 11 + 3, 32)
        self.pointer = mlp(7 + 8, 1)
        self.query = nn.Linear(32, 8)
        self.empty = nn.Linear(32, 1)
        self.pressure = mlp(32, 3)
        self.untied = mlp(32, 6)
        self.control = mlp(32 + 7 + 2, 12)
        self.first = mlp(32 + 12, 38)
        nn.init.zeros_(self.control[-1].weight)
        nn.init.zeros_(self.control[-1].bias)

    def forward(self, x, valid, b, c, g, m, owner):
        t = m["tick"]
        test = owner.test
        arm = self.arm
        now = owner.obs[-1] if t else b["initial26"]
        rear = (g["rear_index"] + 1) * g["rear_mask"]
        if t == 0:
            owner.history30 = []
            hist = b["past_front29"]
            prev = hist[..., 9, :]
            cached = torch.zeros_like(now)
            # Up to five previous observations. Unknown is not a confirmed release.
            for k in range(5, 10):
                cached = torch.where(hist[:, k] > 0, hist[:, k], cached)
            prior = torch.zeros_like(x[..., 0])
            age = torch.full_like(now, 6)
            for k in range(5, 10):
                age = torch.where(hist[:, k] > 0, 10 - k, age)
        else:
            prev, cached, age, prior = m["carry30"]
        old = torch.where((prev > 0) & (prev != now), prev, cached)
        age = torch.where((prev > 0) & (prev != now), 1, age)
        retain = (old != now) & (age <= 5) & compatible(x, b["size"], old)
        if test == "noOld":
            retain = retain & False
        old = torch.where(retain, old, 0)
        f, r = group_features(x, b["size"], now, rear)
        w, _ = opportunities(f, r)
        trail = read_pair(x, b["size"], old)[..., :11]
        flags = torch.stack([now < 0, prev != now, retain], -1).to(x)
        h = self.encoder(torch.cat([c, f, r, w, trail, flags], -1)).tanh()
        pair, ok = successor_features(x, valid, now)
        q = self.query(h).unsqueeze(2).expand(*pair.shape[:-1], 8)
        sc = self.pointer(torch.cat([pair, q], -1)).squeeze(-1).masked_fill(~ok, -1e5)
        ptr = torch.cat([self.empty(h), sc], -1).softmax(-1)
        same = ptr.gather(-1, now.clamp_min(0)[..., None]).squeeze(-1) * (now > 0)
        new = ptr[..., 1:] * (1 - pair[..., 5])
        role = torch.stack([same, ptr[..., 0], new.sum(-1)], -1)
        load = self.pressure(h).sigmoid()
        joint = torch.stack([role * (1 - load), role * load], -1)
        if not t:
            cv = projected_roles(x, b, now)
            if test == "noCV":
                cv = cv * 0
            rate = self.first(torch.cat([h, cv], -1)).reshape(*now.shape, 19, 2) - 4
            cond = torch.cat([torch.zeros_like(rate[..., :1]), rate], -1).softmax(-1)
            owner.conditional = torch.cat(
                [cond[..., :2, :] * 0 + cond.new_tensor([1.0, 0.0, 0.0]), cond[..., 2:, :]], -2
            )
            owner.forecast = cumulative(owner.conditional)
        owner.history30.append((now, ptr, joint, old))
        # Preserve the same inputs, auxiliary losses and expert count in all arms.
        gate = joint
        if arm == "free":
            gate = self.untied(h).softmax(-1).reshape_as(joint)
        if arm == "factor" or test == "factorize":
            gate = factor(joint)
        if arm == "sample" and test != "mean":
            # Persist a sampled pressure for five ticks, refreshing the identity law.
            if t % 5 == 0:
                u = (
                    b["rnd27"][:, t, :, 1]
                    if "rnd27" in b
                    else (torch.rand_like(prior) if self.training else None)
                )
                if u is not None:
                    m["branch30"] = draw(joint.sum(-2), u)[0]
                else:
                    m["branch30"] = None
            if m["branch30"] is not None:
                conditional = joint / joint.sum(-2, keepdim=True).clamp_min(1e-8)
                gate = conditional * m["branch30"][..., None, :]
        prob = gate[..., 1].sum(-1)
        if arm == "forget" or test == "clear":
            prior = torch.where(now != prev, 0.0, prior)
        # The continuous execution memory is separate from the observed role.
        mem = 0.75 * prior + 0.25 * prob if t else prob
        m["carry30"] = (now, old, age + 1, mem)
        state = (
            torch.stack([mem, mem - prior], -1) if arm in ("memory", "forget") else x[..., :2] * 0
        )
        target = (new[..., None] * pair).sum(-2)
        if test == "noTarget":
            target = target * 0
        cmd = self.control(torch.cat([h, target, state], -1)).tanh().unflatten(-1, (3, 2, 2))
        adj = (gate[..., None] * cmd).sum((-3, -2))
        return (
            0.12
            * adj
            * valid[..., None]
            * (torch.arange(valid.shape[1], device=x.device) > 0)[None, :, None]
        )


class Kernel30(Kernel28):
    def __init__(self, arm):
        super().__init__("latent" if arm in ADAPT else ("hybrid" if arm == "unpriced" else arm))
        self.arm30 = arm
        if arm in ADAPT:
            self.adapter = Handoff(arm)

    def forward(self, x, valid, b, g, c, base, m):
        if self.arm30 == "unpriced" and self.test == "normal":
            self.test = "noPointerV"
            try:
                return super().forward(x, valid, b, g, c, base, m)
            finally:
                self.test = "normal"
        out = super().forward(x, valid, b, g, c, base, m)
        if self.arm30 in ADAPT:
            out = out + self.adapter(x, valid, b, c, g, m, self)
        return out


class Flow30(Flow28):
    def __init__(self, arm, h):
        WorldModel.__init__(self, "v14_plain", h)
        self.read = mlp(2 * h, 24)
        self.head27 = Kernel30(arm)
