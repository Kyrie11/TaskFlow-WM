"""New tests preserve the V28 context/pairNow path and add isolated controls."""

import torch
from torch import nn
from tf27.model import WorldModel, mlp
from tf28.model import Kernel28, Flow28
from tf28.pair import PairResponse, read_pair
from .resources import group_features, opportunities, filter_step, surplus
from .config import PAIR
from .outcomes import footprint

EXT = {"joint", "window", "delta", "life", "soft", "physRead", "physMix"}


def cumulative(cond):
    s = cond[..., 0].cumprod(-1)
    before = torch.cat([torch.ones_like(s[..., :1]), s[..., :-1]], -1)
    return torch.cat([s[..., None], (before[..., None] * cond[..., 1:]).cumsum(-2)], -1)


def compatible(x, size, old):
    f = read_pair(x, size, old)
    return (
        (old > 0)
        & (f[..., 0] > -0.07)
        & (f[..., 0] < 2)
        & (f[..., 1].abs() < 0.65)
        & (f[..., 4] > 0.90)
    )


class Relation(PairResponse):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.clock = nn.Parameter(torch.zeros(19, 2))
        # Residual reads the same slots in all five extended arms.
        self.side = mlp(5 + 7 + 7 + 4, 12)
        nn.init.zeros_(self.side[-1].bias)
        self.pressure = mlp(36, 20)

    def forward(self, owner, x, b, c, now, t):
        arm = self.arm
        test = owner.test
        memory = owner.memory29
        old = b["initial26"]
        live = b["eligible26"]
        if not t:
            owner.aux29 = []
            owner.impact = []
            memory["prev29"] = old
            memory["miss29"] = torch.zeros_like(old)
        front = now if t else old
        cached = memory["prev29"]
        missed = (memory["miss29"] + 1) * (front == 0)
        hold = (front == 0) & (missed <= 5) & compatible(x, b["size"], cached)
        if arm == "bridge" and test != "refresh":
            front = torch.where(hold, cached, front)
        memory["miss29"] = missed
        memory["prev29"] = front
        raw = read_pair(x, b["size"], front)
        if test == "noPair":
            raw = raw * 0
        a = torch.cat([raw[..., :11], raw[..., 11:] * 0], -1)
        z = x[..., 3] * 0
        signal = z
        window = z
        state = z[..., None].expand(*z.shape, 4)
        if arm in EXT:
            frontfeat, rear = group_features(x, b["size"], front, owner.rear29)
            w, delta = opportunities(frontfeat, rear)
            if arm == "joint" or test == "noWindow":
                w = w * 0
            if arm != "delta" or test == "zeroDelta":
                delta = delta * 0
            if test == "flipDelta":
                delta = -delta
            if arm == "life":
                state = filter_step(memory, x, b, front, frontfeat, t, test)
            if arm == "soft":
                # Matched recurrent alternative, continuous decays from the same prefix.
                if not t:
                    past = z[..., None].expand(*z.shape, 4)
                    prev_id = front * 0
                    for i in range(10):
                        f = b["past_front29"][:, i]
                        s = surplus(read_pair(b["x"][:, i], b["size"], f))
                        past = smooth(past, s, f, prev_id)
                        prev_id = f
                else:
                    past, prev_id = memory["soft29"]
                state = smooth(past, surplus(frontfeat), front, prev_id)
                memory["soft29"] = (state, front)
            if test == "noLife":
                state = state * 0
            extra = torch.cat([rear, w, delta, state], -1)
            a = frontfeat
            a = torch.cat([a, z[..., None]], -1) + 0.5 * self.side(extra).tanh()
            signal = delta.abs().sum(-1)
            window = w[..., 2]
        f = torch.cat([c, a], -1)
        if not t:
            logits = self.rates(f).reshape(*old.shape, 19, 2) - 4.0
            cond = torch.cat([torch.zeros_like(logits[..., :1]), logits], -1).softmax(-1)
            cond = torch.cat(
                [
                    torch.zeros_like(cond[..., :2, :]) + cond.new_tensor([1.0, 0.0, 0.0]),
                    cond[..., 2:, :],
                ],
                -2,
            )
            owner.conditional = cond
            owner.forecast = cumulative(cond)
            if arm in ("physRead", "physMix"):
                owner.pressure_logits = self.pressure(f) - 4.0
                hazard = owner.pressure_logits.sigmoid()
                hazard = torch.cat([hazard[..., :2] * 0, hazard[..., 2:]], -1)
                owner.pressure_cdf = 1 - (1 - hazard).cumprod(-1)
                at_start, _ = footprint(b["x"][None, :, 10:11], b["size"], old)
                memory["initial_pressure"] = at_start[0, :, 0].float()
        prob = owner.forecast[..., min(t, 18), :]
        if arm == "physMix" and test != "laneGate":
            event = owner.pressure_cdf[..., min(19, t)]
            initial = memory["initial_pressure"]
            prob = torch.stack([1 - event, event * initial, event * (1 - initial)], -1)
        if arm == "uniform":
            prob = prob * 0 + 1.0 / 3
        if arm == "clock":
            clock = torch.cat([self.clock[:, :1] * 0, self.clock - 4.0], -1).softmax(-1)
            clock = torch.cat([clock[:2] * 0 + clock.new_tensor([1.0, 0.0, 0.0]), clock[2:]], 0)
            prob = prob * 0 + cumulative(clock)[min(t, 18)]
        if test == "constant":
            prob = prob * 0 + prob.new_tensor([0.8, 0.15, 0.05])
        if test == "noMix":
            prob = prob * 0 + prob.new_tensor([1.0, 0.0, 0.0])
        cmd = self.control(f).reshape(*old.shape, 3, 2).tanh()
        shift = 0.15 * live[..., None] * (cmd * prob[..., None]).sum(-2)
        if owner.record:
            keep = 0.15 * live[..., None] * cmd[..., 0, :]
            owner.impact.append(
                torch.stack(
                    [shift.abs().sum(-1), (shift - keep).abs().sum(-1), z, z, live.float()], -1
                )
            )
            if arm != "life":
                state = state * 0
            owner.aux29.append(
                torch.stack(
                    [
                        hold.float() * float(arm == "bridge" and test != "refresh"),
                        window,
                        signal,
                        *state.unbind(-1),
                    ],
                    -1,
                )
                * live[..., None]
            )
        return shift


def smooth(prev, slack, front, old):
    decay = prev.new_tensor([0.0, 0.5, 0.8, 0.95])
    q = (-slack / 2).sigmoid()[..., None]
    return (
        torch.where((front != old)[..., None], q, prev * decay + (1 - decay) * q)
        * (front > 0)[..., None]
    )


class Kernel29(Kernel28):
    def __init__(self, arm):
        # Allocate the standard V28 modules in their original order.
        custom = arm in PAIR and arm not in {"pairMem", "pairCtx"}
        super().__init__("pairNow" if custom else arm)
        if custom:
            # Restore identical initial base parameters for direct comparisons.
            base = self.pair.state_dict()
            self.pair = Relation(arm)
            self.pair.load_state_dict(base, strict=False)
        self.arm29 = arm

    def forward(self, x, valid, b, g, c, base, m):
        self.memory29 = m
        self.rear29 = (g["rear_index"] + 1) * g["rear_mask"]
        out = super().forward(x, valid, b, g, c, base, m)
        self.memory29 = None
        return out


class Flow29(Flow28):
    def __init__(self, arm, h):
        WorldModel.__init__(self, "v14_plain", h)
        self.read = mlp(2 * h, 24)
        self.head27 = Kernel29(arm)
