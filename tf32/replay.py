"""Frozen, paired mediator interventions. A tape contains generated decisions, never labels.
Do not use the tape to predict another scenario or to evaluate an alternative ego action.
"""

import torch
import torch.nn.functional as F

from taskflow.model import rollout
from tf24.model import hist
from tf27.model import dotw
from tf27.resources import catalog, search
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
        evt, chosen = self.tape[t]
        if self.training:
            raise RuntimeError("Replay requires eval mode")
        if not t:
            self.inadmissible = []
            self.reset = []
            self.obs = []
            m["last"] = c * 0
            m["xi"] = c[..., :3] * 0

        # Match Kernel28's candidate axis throughout the MLPs, search and
        # reductions. Recompute geometry from THIS rollout, never copy a state.
        candidates, _ = catalog(x, valid, b, g)
        old = m["core"] if t else candidates[:, :, 0]
        index = chosen if bind or not t else old
        change = evt.ne(0)
        refresh = change & (bool(renew) or t == 0)
        move = change & (bool(reset) or t == 0)
        m["core"] = index

        # Slot zero carries an existing anchor (possibly with a new binding).
        # A renewal uses a fresh slot even if its resource did not change.
        # If the forced tuple has left the proposals, put it in the first
        # fresh slot. Do not silently substitute another binding.
        match = (candidates == index[:, :, None]).all(-1)
        slot = torch.where(refresh, 1 + match.long().argmax(-1), 0)
        core = torch.cat([old[:, :, None], candidates], 2)
        select = F.one_hot(slot, core.size(2))
        core = torch.where(select.bool()[..., None], index[:, :, None], core)
        select = select.to(c)
        typ = core[..., 0]
        typed = F.one_hot(typ, 6).to(c)

        def repeat(y):
            return y[:, :, None].expand(-1, -1, core.size(2), -1)

        def noise(i, n):
            if "rnd27" in b:
                return b["eps27"][:, t, :, i : i + n]
            return x.new_zeros((*valid.shape, n))

        if not t:
            pr = self.preference(hist(x, b))
            m["pref"] = torch.cat([pr[..., :2] + 0.15 * noise(0, 2), pr[..., 2:]], -1)
        pr = m["pref"]
        seed = self.seed(torch.cat([repeat(c), typed], -1))
        seed = torch.stack(
            [
                2 + 31 * (pr[..., 1:2] + seed[..., 0] - 1).sigmoid(),
                1.2 + 0.45 * (pr[..., 4:5] + seed[..., 1]).tanh(),
                0.35 * seed[..., 2].tanh(),
            ],
            -1,
        )
        if not t:
            m["anchor"] = seed[:, :, 0]
        anchors = torch.cat([m["anchor"][:, :, None], seed[:, :, 1:]], 2)
        scale = x.new_tensor([2.0, 0.2, 0.3])
        xi = m["xi"]
        prior = m["anchor"] + scale * xi.tanh()
        target = torch.cat([prior[:, :, None], seed[:, :, 1:]], 2)
        raw, vis, delta, best, ok = search(
            x,
            b,
            valid,
            core,
            target,
            count=8,
            weights=0.5 + self.importance[typ].sigmoid(),
        )
        self.inadmissible.append(~ok.gather(2, slot[..., None]).squeeze(2))
        scale_a = x.new_tensor([20.0, 2.0, 1.0])
        extra = torch.cat([raw[..., :4], raw[..., 7:9]], -1)
        feat = self.encode(
            torch.cat([repeat(c), typed, raw, vis, extra, anchors / scale_a], -1).clamp(
                -5, 5
            )
        )
        anchor = dotw(select, anchors)
        anchor = anchor + refresh[..., None] * noise(2, 3).tanh() * x.new_tensor(
            [0.5, 0.05, 0.05]
        )
        anchor = torch.cat([anchor[..., :1].clamp(2, 33), anchor[..., 1:]], -1)
        m["anchor"] = anchor
        keep = (~move)[..., None].to(c)
        if not t or self.test != "keepXi":
            xi = keep * xi + move[..., None] * 0.1 * noise(5, 3)
        last = m["last"] if t and self.test == "keepGRU" else keep * m["last"]
        f = dotw(select, feat)
        state = self.state(f.flatten(0, 1), last.flatten(0, 1)).reshape_as(c)
        m["last"] = state
        out = self.adapt(torch.cat([state, xi], -1))
        difference = (delta * x.new_tensor([8.0, 8.0, 8.0, 8.0, 4.0, 1.0])).clamp(-3, 3)
        exp = dotw(select, difference)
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
        rel = dotw(select, raw)
        v = x[..., 3]
        brake = (2 + eta[..., 1] * v - rel[..., 0] * 30).relu() * (index[..., 2] > 0)
        boost = (2 - rel[..., 1] * 30).relu() * (index[..., 3] > 0) * (brake <= 0)
        speed = v + 2 * xi[..., 0].tanh() if self.test == "center" else eta[..., 0]
        goal = (speed - 0.4 * brake + 0.2 * boost).clamp(0, 35)
        accel = (
            (0.08 + 0.52 * pr[..., 2].sigmoid()) * (goal - v)
            - (0.02 + 0.38 * pr[..., 3].sigmoid()) * x[..., 4]
            + 0.25 * pr[..., 0].tanh()
            + 0.2 * (select * best).sum(-1)
        )
        steer = (-0.7 * rel[..., 5] - 0.08 * (rel[..., 4] * 4 - eta[..., 2])) * rel[
            ..., 9
        ]
        add = (
            torch.stack([accel / 4, steer], -1).tanh()
            + 0.35 * self.residual(torch.cat([state, xi, anchor / scale_a], -1)).tanh()
        )
        self.reset.append(move.float() if t else v * 0)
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
