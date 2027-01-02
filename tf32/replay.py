"""Frozen, paired mediator interventions. A tape contains generated decisions, never labels.
Do not use the tape to predict another scenario or to evaluate an alternative ego action.
"""

import torch
import torch.nn.functional as F

from taskflow.model import rollout
from tf24.model import hist
from tf27.resources import search
from tf28.model import Kernel28
from tf30.model import Flow30

# Resource identity, reference renewal, local state reset.
MODES = {
    "none": (0, 0, 0),
    "local": (0, 0, 1),
    "refresh": (1, 1, 0),
    "both": (1, 1, 1),
    "role": (1, 0, 0),
    "anchor": (0, 1, 0),
    "keepGRU": (1, 1, 1),
    "keepXi": (1, 1, 1),
    "center": (1, 1, 1),
    "noExec": (1, 1, 1),
}


class ReplayKernel(Kernel28):
    def forward(self, x, valid, b, g, c, base, m):
        t = m["tick"]
        if self.test not in MODES:
            return super().forward(x, valid, b, g, c, base, m)
        bind, renew, reset = MODES[self.test]
        evt, index = self.tape[t]
        if not t:
            self.inadmissible = []
            self.reset = []
            self.obs = []
            m["core"] = index
            m["last"] = torch.zeros_like(c)
            m["xi"] = torch.zeros_like(c[..., :3])
        change = evt.ne(0)
        if bind:
            m["core"] = index
        index = m["core"]
        typ = index[..., 0]
        typed = F.one_hot(typ, 6).to(c)

        def noise(i, n):
            return (
                b["eps27"][:, t, :, i : i + n]
                if "eps27" in b
                else c.new_zeros(*typ.shape, n)
            )

        if not t:
            pr = self.preference(hist(x, b))
            m["pref"] = torch.cat([pr[..., :2] + 0.15 * noise(0, 2), pr[..., 2:]], -1)
        pr = m["pref"]
        seed = self.seed(torch.cat([c, typed], -1))
        seed = torch.stack(
            [
                2 + 31 * (pr[..., 1] + seed[..., 0] - 1).sigmoid(),
                1.2 + 0.45 * (pr[..., 4] + seed[..., 1]).tanh(),
                0.35 * seed[..., 2].tanh(),
            ],
            -1,
        )
        # Birth is identical in every condition. A new anchor uses current simulated
        # geometry, not a reference value copied from a future state of the tape.
        refresh = change & (bool(renew) or t == 0)
        move = change & (bool(reset) or t == 0)
        if not t:
            m["anchor"] = seed
        anchor = torch.where(refresh[..., None], seed, m["anchor"])
        scale = x.new_tensor([2.0, 0.2, 0.3])
        xi = m["xi"]
        target = anchor + torch.where(refresh[..., None], 0.0, scale * xi.tanh())
        raw, vis, delta, best, ok = search(
            x,
            b,
            valid,
            index.unsqueeze(2),
            target.unsqueeze(2),
            weights=(0.5 + self.importance[typ].sigmoid()).unsqueeze(2),
        )
        rel = raw.squeeze(2)
        self.inadmissible.append(~ok.squeeze(2))
        val = vis.squeeze(2)
        scale_a = x.new_tensor([20.0, 2.0, 1.0])
        f = self.encode(
            torch.cat(
                [c, typed, rel, val, rel[..., :4], rel[..., 7:9], anchor / scale_a], -1
            ).clamp(-5, 5)
        )
        anchor = anchor + refresh[..., None] * noise(2, 3).tanh() * x.new_tensor(
            [0.5, 0.05, 0.05]
        )
        anchor = torch.cat([anchor[..., :1].clamp(2, 33), anchor[..., 1:]], -1)
        m["anchor"] = anchor
        if t == 0 or self.test != "keepXi":
            xi = torch.where(move[..., None], 0.1 * noise(5, 3), xi)
        last = (
            m["last"]
            if t and self.test == "keepGRU"
            else torch.where(move[..., None], 0.0, m["last"])
        )
        state = self.state(f.flatten(0, 1), last.flatten(0, 1)).reshape_as(c)
        m["last"] = state
        out = self.adapt(torch.cat([state, xi], -1))
        exp = (delta.squeeze(2) * x.new_tensor([8.0, 8.0, 8.0, 8.0, 4.0, 1.0])).clamp(
            -3, 3
        )
        if self.test == "noExec":
            exp = exp * 0
        shift = (out[..., 3:21].unflatten(-1, (3, 6)) * exp[..., None, :]).sum(-1)
        xi = (
            0.91 * xi
            + 0.1 * (out[..., :3] + shift).tanh()
            + 0.1**0.5 * (0.02 + 0.16 * out[..., 21:].sigmoid()) * noise(8, 3)
        )
        m["xi"] = xi
        eta = anchor + scale * xi.tanh()
        v = x[..., 3]
        brake = (2 + eta[..., 1] * v - rel[..., 0] * 30).relu() * (index[..., 2] > 0)
        boost = (2 - rel[..., 1] * 30).relu() * (index[..., 3] > 0) * (brake <= 0)
        speed = v + 2 * xi[..., 0].tanh() if self.test == "center" else eta[..., 0]
        goal = (speed - 0.4 * brake + 0.2 * boost).clamp(0, 35)
        accel = (
            (0.08 + 0.52 * pr[..., 2].sigmoid()) * (goal - v)
            - (0.02 + 0.38 * pr[..., 3].sigmoid()) * x[..., 4]
            + 0.25 * pr[..., 0].tanh()
            + 0.2 * best.squeeze(2)
        )
        steer = (-0.7 * rel[..., 5] - 0.08 * (rel[..., 4] * 4 - eta[..., 2])) * rel[
            ..., 9
        ]
        add = (
            torch.stack([accel / 4, steer], -1).tanh()
            + 0.35 * self.residual(torch.cat([state, xi, anchor / scale_a], -1)).tanh()
        )
        self.reset.append(move.float())
        active = valid.clone()
        active[:, 0] = False
        return base + active[..., None] * add


class Replay(Flow30):
    def __init__(self, h):
        super().__init__("hybrid", h)
        self.head27 = ReplayKernel("hybrid")

    @torch.no_grad()
    def record_choices(self, b, noise, steps=20, ego_actions=None):
        head = self.head27
        head.record = False
        head.test = "normal"
        x = rollout(self, b, 10, steps, noise=noise, ego_actions=ego_actions)["x"]
        head.tape = [(e[0].clone(), e[1].clone()) for e in head.events]
        return x
