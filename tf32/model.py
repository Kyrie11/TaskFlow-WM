"""One continuous backbone, local execution and reference innovations.
Identity/pressure/phase predictions are made from current simulated states only.
The three velocity phases are observable proxies, not inferred private intentions.
"""

import torch
from torch import nn

from tf28.model import Kernel28
from tf28.pair import read_pair
from tf29.outcomes import footprint
from tf29.resources import surplus
from tf30.model import Flow30
from tf31.probe import project, role

ARMS = (
    "plain",
    "dense",
    "cv",
    "fixed",
    "scalar",
    "soft",
    "switch",
    "blind",
    "instant",
    "product",
)


def phase(dv):
    return 1 + (dv >= 0.5).long() - (dv <= -0.5).long()


def mlp(d, o):
    return nn.Sequential(nn.Linear(d, 48), nn.SiLU(), nn.Linear(48, o))


def pressure(x, size, j):
    """Keep aligned old vehicle evidence even with no recognized current leader."""
    f = read_pair(x, size, j)
    active, aligned = footprint(x[None, :, None], size, j)
    aligned = aligned[0, :, 0]
    gap = surplus(f)
    closing = (-10 * f[..., 2]).clamp(0.0, 15.0)
    demand = ((3 + 0.5 * closing - gap) / 6).clamp(0.0, 1.0) * aligned
    return active[0, :, 0].float(), demand


def curved(x):
    y = project(x, True)
    length = (y[..., :2] - x[..., :2]).norm(dim=-1)
    dh = (length * x[..., 5]).clamp(-0.75, 0.75)
    mid = x[..., 2] + 0.5 * dh
    return torch.cat(
        [
            x[..., :2] + length[..., None] * torch.stack([mid.cos(), mid.sin()], -1),
            (x[..., 2] + dh)[..., None],
            y[..., 3:],
        ],
        -1,
    )


def available(j, valid):
    seen = valid.gather(1, (j - 1).clamp_min(0))
    return torch.where((j > 0) & seen, j, 0)


class Response(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.mix = mlp(27 + 4 * 7, 4)
        self.stage = mlp(27 + 11, 3)
        self.control = mlp(27 + 11 + 3, 4)
        nn.init.zeros_(self.control[-1].weight)
        nn.init.zeros_(self.control[-1].bias)

    def propose(self, x, valid, b, c, m, ref, trail):
        # Evaluate a shared set of short projections. Never use logged ego requests.
        with torch.no_grad():
            f = []
            ids = []
            cv = project(x, False)
            for i, y in enumerate((cv, cv, project(x, True), curved(x))):
                j = ref if not i else role(y, b)
                ids.append(j)
                u, old = pressure(y, b["size"], ref)
                v, new = pressure(y, b["size"], j)
                f.append(
                    torch.stack(
                        [u, v, old, new, (j > 0) & (j != ref), j == 0, j < 0], -1
                    ).to(x)
                )
            f = torch.stack(f, -2)
            ids = torch.stack(ids, -1)
            _, stress = pressure(x, b["size"], ref)
            _, cache = pressure(x, b["size"], trail)
            known = (ref >= 0).float()
        ctx = torch.cat([c, x[..., 3:] / x.new_tensor([20.0, 4.0, 0.1])], -1)
        evidence = f[..., 2:4].amax(-1)
        blind = self.arm == "blind"
        if blind:
            # Erase attribution only. Preserve the unordered bottleneck before averaging.
            u, v, old, new, change, empty, unk = f.unbind(-1)
            f = torch.stack(
                [
                    0.5 * (u + v),
                    0.5 * (u + v),
                    0.5 * (old + new),
                    0.5 * (old + new),
                    change,
                    empty,
                    unk,
                ],
                -1,
            )
        # Same unordered input for the identity scorer in both full and blind arms.
        u, v, old, new, change, empty, unk = f.unbind(-1)
        mix_input = torch.stack(
            [u + v, old + new, evidence, change, empty, unk, (ids == ref[..., None])],
            -1,
        )
        weights = self.mix(torch.cat([ctx, mix_input.flatten(-2)], -1)).softmax(-1)
        if self.arm == "cv":
            # The same tangent projection used by the prefix comparator, with a
            # fixed mixing law. No learned identity correction on this arm.
            weights = torch.zeros_like(weights)
            weights[..., 1] = 1
        idx = torch.where(ids < 0, x.shape[1] + 1, ids)
        ptr = x.new_zeros((*ref.shape, x.shape[1] + 2)).scatter_add(-1, idx, weights)
        u, v, old, new, change, empty, unk = f.unbind(-1)

        def expect(z):
            return (z * weights).sum(-1)

        past = cache if self.arm != "instant" else cache * 0
        bottleneck = expect(evidence)
        if self.arm == "product":
            # Same scorer. Break only cross-projection pairing in this statistic.
            table = weights.unsqueeze(-1) * weights.unsqueeze(-2)
            bottleneck = (
                table * torch.maximum(old.unsqueeze(-1), new.unsqueeze(-2))
            ).sum((-1, -2))
        # At t0 there is no borrowed local state if no physical evidence exists.
        strength = torch.maximum(torch.maximum(stress, past), bottleneck).clamp(0, 1)
        features = torch.stack(
            [
                stress,
                past,
                expect(u),
                expect(v),
                expect(old),
                expect(new),
                expect(change),
                expect(empty),
                expect(unk),
                bottleneck,
                known,
            ],
            -1,
        )
        if self.arm == "plain":
            features = 0.0 * features
        logits = self.stage(torch.cat([ctx, features], -1))
        p = logits.softmax(-1)
        if self.arm == "scalar":
            # A continuous speed increment. Basis functions keep input width fixed.
            dv = 2 * logits.mean(-1).tanh()
            m["pred32"] = dv
            p = (
                -2 * (dv[..., None] - dv.new_tensor([-1.0, 0.0, 1.0])).square()
            ).softmax(-1)
        if self.arm in ("plain", "dense"):
            strength = torch.ones_like(stress)
        return ctx, features, p, strength, ptr

    def forward(self, x, valid, b, c, m, head):
        t = m["tick"]
        ref = b["initial26"] if not t else head.obs[-1]
        if not t:
            head.blocks = []
            head.scalars = {}
            head.steps = []
            past = b["past_front29"][:, 5:10]
            trail = ref * 0
            age = ref * 0 + 9
            for i in range(5):
                use = (past[:, i] > 0) & (past[:, i] != ref)
                trail = torch.where(use, past[:, i], trail)
                age = torch.where(use, 5 - i, age)
            m["ref32"] = ref
            m["old32"], m["age32"] = trail, age
            m["vel32"] = torch.where(b["valid"][:, 5], b["x"][:, 5, :, 3], x[..., 3])
            m["corr32"] = x[..., :2] * 0
        prev = m["ref32"]
        lost = (prev > 0) & (prev != ref)
        age = torch.where(lost, 1, m["age32"] + int(t > 0))
        old = available(torch.where(lost, prev, m["old32"]), valid)
        trail = torch.where((age <= 5) & (old != ref), old, 0)
        m.update(ref32=ref, old32=trail, age32=age)
        if t % 5 == 0:
            ctx, feat, p, w, ptr = self.propose(x, valid, b, c, m, ref, trail)
            prev_dv = x[..., 3] - m["vel32"]
            oldphase = phase(prev_dv)
            m["vel32"] = x[..., 3]
            rho = 1 - p.gather(-1, oldphase[..., None]).squeeze(-1)
            if self.arm == "scalar":
                head.scalars[t] = m["pred32"]
                rho = 1 - (-(m["pred32"] - prev_dv).abs()).exp()
            if self.arm == "fixed":
                rho = torch.full_like(rho, 0.5)
            if self.arm == "switch":
                if "rnd27" in b:
                    uniform = b["rnd27"][:, t, :, 1]
                elif self.training:
                    uniform = torch.rand_like(rho)
                else:
                    uniform = torch.full_like(rho, 0.5)
                rho = (uniform < rho).to(rho) + (rho - rho.detach())
            raw = self.control(torch.cat([ctx, feat, p], -1)).tanh()
            if not t:
                m["goal32"] = raw[..., 2:]
            else:
                m["goal32"] = torch.lerp(m["goal32"], raw[..., 2:], rho[..., None])
            # Include the full joint bottleneck as a gate, not an additive raw brake.
            m["pressure32"] = w
            m["local32"] = raw[..., :2]
            head.blocks.append((t, ref, ptr, p, oldphase, rho, w))
        # Decay through release. Never overwrite a vehicle state or the slow GRU.
        desired = (
            0.12 * m["pressure32"][..., None] * (0.5 * m["local32"] + 0.5 * m["goal32"])
        )
        delta = torch.lerp(m["corr32"], desired, 0.25)
        m["corr32"] = delta
        active = valid.clone()
        active[:, 0] = False
        head.steps.append(delta.detach().norm(dim=-1))
        return delta * active[..., None]


class Head(Kernel28):
    def __init__(self, arm):
        super().__init__("latent")
        self.response = Response(arm)

    def forward(self, x, valid, b, g, c, base, m):
        control = super().forward(x, valid, b, g, c, base, m)
        return control + self.response(x, valid, b, c, m, self)


class Net(Flow30):
    def __init__(self, arm, hidden):
        super().__init__("latent", hidden)
        self.head27 = Head(arm)
        self.requires_grad_(False)
        self.head27.response.requires_grad_(True)


def auxiliary(head, b, q):
    # Supervise only after the rollout. Multi-step labels use current simulated ref.
    from tf30.targets import target

    terms = []
    for t, ref, ptr, p, _, _, _ in head.blocks:
        _, nxt, eligible, _, _ = target(b, q, t, ref)
        brier = (
            ptr.square().sum(-1)
            + 1
            - 2 * ptr.gather(-1, nxt.clamp_min(0)[..., None]).squeeze(-1)
        )
        dv = b["x"][:, 15 + t, :, 3] - b["x"][:, 10 + t, :, 3]
        mask = b["valid"][:, 10 : 16 + t].all(1)
        mask[:, 0] = False
        err = -p.gather(-1, phase(dv)[..., None]).squeeze(-1).clamp_min(1e-8).log()
        if t in head.scalars:
            err = torch.nn.functional.smooth_l1_loss(
                head.scalars[t], dv, reduction="none"
            )
        terms.append(
            0.05 * (brier * eligible).sum() / eligible.sum().clamp_min(1)
            + 0.03 * (err * mask).sum() / mask.sum().clamp_min(1)
        )
    return torch.stack(terms).mean()
