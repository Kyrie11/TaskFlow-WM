"""V27 competing events with a recurrent, resource-bound generative state."""

import torch
from torch import nn
from torch.nn import functional as F
from types import MethodType
from taskflow.model import WorldModel
from taskflow.features_v11 import context, geometry
from taskflow.physics import decode
from tf24.model import hist
from tf25.model import fc
from tf26.model import build as old
from .resources import catalog, search
from .config import PLAN, BASE


def mlp(n, m):
    return nn.Sequential(nn.Linear(n, 48), nn.SiLU(), nn.Linear(48, m))


def dotw(w, y):
    return (w[..., None] * y).sum(-2)


def draw(prob, u=None):
    if u is None:
        i = prob.argmax(-1)
    else:
        cdf = prob.cumsum(-1)
        i = (u[..., None] * cdf[..., -1:] >= cdf).sum(-1).clamp_max(prob.size(-1) - 1)
        i = torch.where(prob.gather(-1, i[..., None]).squeeze(-1) > 0, i, prob.argmax(-1))
    y = F.one_hot(i, prob.size(-1)).to(prob)
    return y + (prob - prob.detach()), i


def competing(scores, gate, allow, deadline=None):
    rate = F.softplus(scores) * torch.stack([gate, allow.float()], -1)
    total = rate.sum(-1, keepdim=True)
    end = -torch.expm1(-0.1 * total)
    split = rate / total.clamp_min(1.0e-20)
    if deadline is not None:
        end = torch.where(deadline[..., None], 1.0, end)
        split = torch.where(total > 0, split, scores.new_tensor([0.0, 1.0]))
    return torch.cat([1 - end, end * split], -1)


def changed_series(series, first):
    """First confirmed observable change on a rollout. Unknowns cannot be exits."""
    a = torch.cat([first[:, None], series], 1)
    w = a.unfold(1, 3, 1)
    to = w[..., 2]
    hit = (w == to[..., None]).all(-1) & (to >= 0) & (to != first[:, None])
    first_hit = hit & (hit.long().cumsum(1) == 1)
    z = torch.stack([first_hit & (to == 0), first_hit & (to > 0)], -1).float()
    return torch.cat([z[:, :1] * 0, z], 1)


class Calibration(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.plan = fc(6, 4)
        self.test = "normal"
        self.record = False

    def forward(self, x, valid, b, mem):
        v = x[..., 3]
        a = x[..., 4]
        if not mem["tick"]:
            self.gains = []
            w = self.plan(hist(x, b))
            mem["plan"] = (
                v,
                0.18 * w[..., 0].tanh(),
                0.06 * w[..., 1].sigmoid(),
                0.06 * w[..., 2].sigmoid(),
                4 * w[..., 3].tanh(),
            )
        v0, bias, k, d, offset = mem["plan"]
        if self.record:
            self.gains.append(
                torch.stack(
                    [
                        bias if self.arm not in ("strong", "damp") else v * 0,
                        k
                        if self.arm in ("gain", "freeSpeed", "speedAnchor") and self.test != "noK"
                        else v * 0,
                        d if self.arm not in ("strong", "bias") and self.test != "noD" else v * 0,
                    ],
                    -1,
                )
            )
        if self.arm == "strong":
            return v * 0
        u = bias if self.arm != "damp" else v * 0
        if self.arm not in ("bias",) and self.test != "noD":
            u = u - d * a
        if self.arm in ("gain", "freeSpeed", "speedAnchor") and self.test != "noK":
            ref = v0 if self.arm == "speedAnchor" and self.test != "recenter" else v
            goal = 17.5 + 4.375 * offset if self.arm == "freeSpeed" else (ref + offset).clamp(0, 35)
            u = u + k * (goal - v)
        mask = valid.clone()
        mask[:, 0] = False
        return 0.18 * (u / 0.18).tanh() * mask


def calibrate(self, x, mask, b, h, anchor=None, prepared=None, memory=None):
    mu, log, h = WorldModel.decide(self, x, mask, b, h, anchor, prepared, memory)
    return mu + F.pad(self.head27(x, mask, b, memory)[..., None], (0, 1)), log, h


def build(a, arm, weights):
    if arm in BASE + PLAN:
        net = old(a, "strong", weights)
        del net.head26
        net.head27 = Calibration(arm)
        net.decide = MethodType(calibrate, net)
        return net
    return Flow(arm, a.hidden)


METRICS = "reset complete interrupt age dwell invalid pinned follow gap side zone corridor V dV exposure exec_shift p_end alt availability anchor_shift bias k d sigma acceleration_effect saturation".split()


class Kernel(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.test = "normal"
        self.arm = arm
        self.record = False
        self.preference = mlp(6, 7)
        self.seed = mlp(24 + 6, 3)
        self.encode = mlp(24 + 6 + 11 + 6 + 6 + 3, 24)
        self.choose = mlp(24, 1)
        self.end = mlp(24 + 3 + 3 + 3 + 6 + 2, 2)
        self.adapt = mlp(24 + 3, 3 + 18 + 3)
        self.global_w = nn.Parameter(torch.zeros(3, 6))
        self.residual = mlp(24 + 3 + 3, 2)
        self.unstructured = nn.Sequential(
            nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 24)
        )
        self.state = nn.GRUCell(24, 24)
        self.proxy = mlp(24 + 2, 3)
        self.smoother = nn.GRU(4, 16, bidirectional=True, batch_first=True)
        self.posterior = mlp(24 + 32, 1)
        self.reconstruct = mlp(24, 3)
        self.importance = nn.Parameter(torch.zeros(6, 4))

    def forward(self, x, valid, b, g, c, base, m):
        t = m["tick"]
        arm = self.arm
        test = self.test
        stochastic = "rnd27" in b
        if not t:
            self.diag = []
            self.obs = []
            self.weak = []
            self.reset = []
            self.events = []
            self.reg = []
            self.paths = []

        def random_slot(j):
            if stochastic:
                return b["rnd27"][:, t, :, j]
            return torch.rand_like(x[..., 3]) if self.training else None

        def noise(a, n):
            if stochastic:
                return b["eps27"][:, t, :, a : a + n]
            return (
                torch.randn_like(x[..., 0, None].expand(-1, -1, n))
                if self.training
                else x.new_zeros((*valid.shape, n))
            )

        active = valid.clone()
        active[:, 0] = False
        current = torch.where(
            g["front_mask"] & (g["front_gap"] <= 60), g["front_index"] + 1, 0
        ).masked_fill(~g["lane_ok"], -1)
        self.obs.append(current)
        v = x[..., 3]
        a = x[..., 4]
        z = v * 0
        if not t:
            pref = self.preference(hist(x, b))
            eps = noise(0, 2) if test not in ("noPreference", "noNoiseState") else z[..., None]
            m["pref"] = torch.cat([pref[..., :2] + 0.15 * eps, pref[..., 2:]], -1)
            m["age"] = z
            m["dwell"] = z
            m["xi"] = c[..., :3] * 0
            m["last"] = c * 0
        pr = m["pref"]
        bias = 0.25 * pr[..., 0].tanh()
        k = 0.08 + 0.52 * pr[..., 2].sigmoid()
        d = 0.02 + 0.38 * pr[..., 3].sigmoid()
        if test == "noBias":
            bias = z
        if arm in ("context", "latent"):
            # Unstructured memory baseline, additional active MLP capacity.
            state = self.state(
                (c + self.unstructured(c)).flatten(0, 1), m["last"].flatten(0, 1)
            ).reshape_as(c)
            if arm == "latent":
                # Continuous slow memory, no discrete binding or resets.
                state = 0.85 * m["last"] + 0.15 * state if t else state
            m["last"] = state
            u = self.residual(torch.cat([state, pr[..., :6]], -1))
            self.weak.append(self.proxy(torch.cat([state, z[..., None].expand(-1, -1, 2)], -1)))
            self.reset.append(z)
            return base + u.tanh() * active[..., None]
        core, mask = catalog(x, valid, b, g)
        if test == "noConflict":
            mask = mask & (core[..., 0] != 4)
        if test == "noGap":
            mask = mask & (core[..., 0] != 2) & (core[..., 0] != 3)
        mask = torch.cat([torch.ones_like(mask[..., :1]), mask[..., 1:]], -1)
        if t:
            old = m["core"]
        else:
            old = core[:, :, 0]
        core = torch.cat([old[:, :, None], core], 2)
        typ = core[..., 0]
        same = (core[:, :, 1:] == old[:, :, None]).all(-1)
        typed = F.one_hot(typ, 6).to(c)
        repeat = lambda y: y[:, :, None].expand(-1, -1, core.size(2), -1)
        seed = self.seed(torch.cat([repeat(c), typed], -1))
        # Anchors in resource coordinates. Lower speed tolerance and time headway stay bounded.
        free = 2 + 31 * (pr[..., 1:2] + seed[..., 0] - 1).sigmoid()
        seed = torch.stack(
            [free, 1.2 + 0.45 * (pr[..., 4:5] + seed[..., 1]).tanh(), 0.35 * seed[..., 2].tanh()], -1
        )
        if not t:
            m["anchor"] = seed[:, :, 0]
        anchors = torch.cat([m["anchor"][:, :, None], seed[:, :, 1:]], 2)
        xi = m["xi"]
        scale = x.new_tensor([2.0, 0.2, 0.3])
        target = torch.cat([(m["anchor"] + scale * xi.tanh())[:, :, None], seed[:, :, 1:]], 2)
        w = 0.5 + self.importance[typ].sigmoid()
        raw, Fvis, delta, best, ok = search(
            x, b, valid, core, target, count=32 if test == "p32" else 8, weights=w
        )
        mask = mask & ok[:, :, 1:]
        allow = (mask & ~same).any(-1)
        V = Fvis[..., 4]
        # Keep masks, raw motion and candidate cardinality matched. Fvis and delta are separate paths.
        named = arm not in ("geometry",) and test != "noV"
        if not named:
            V = V * 0
            Fvis = Fvis * 0
            best = best * 0
        use = arm in (
            "hybrid",
            "relative",
            "fixed",
            "direct",
            "exec",
            "event",
            "noGRU",
            "long",
            "fresh",
            "pin",
            "discover",
            "memoryless",
            "routes",
        )
        difference = (
            (delta * x.new_tensor([8.0, 8.0, 8.0, 8.0, 4.0, 1.0])).clamp(-3, 3) if use else delta * 0
        )
        if test == "noV":
            difference = difference * 0
        if test == "flip":
            difference = -difference
        if test == "wrong":
            order = (
                torch.arange(valid.size(1), device=x.device)
                .expand_as(valid)
                .masked_fill(~active, valid.size(1))
                .sort(1)
                .values
            )
            j = order.gather(
                1, active.long().cumsum(1) % active.sum(1, keepdim=True).clamp_min(1)
            ).clamp_max(valid.size(1) - 1)
            difference = (
                difference.gather(1, j[..., None, None].expand_as(difference)) * active[..., None, None]
            )
        # Keep the current-geometry encoder independent of the explicit exposure.
        normalized = anchors / x.new_tensor([20.0, 2.0, 1.0])
        feat = self.encode(
            torch.cat(
                [repeat(c), typed, raw, Fvis, torch.cat([raw[..., :4], raw[..., 7:9]], -1), normalized],
                -1,
            ).clamp(-5, 5)
        )
        logits = (
            self.choose(feat[:, :, 1:]).squeeze(-1)
            - (0.0 if test == "noPointerV" else 0.7) * V[:, :, 1:]
        )

        def policy(mk):
            fallback = torch.cat([torch.ones_like(mk[..., :1]), mk[..., 1:]], -1)
            return logits.masked_fill(
                ~torch.where(mk.any(-1, keepdim=True), mk, fallback), -1e8
            ).softmax(-1)

        renew = policy(mask)
        replace = policy(mask & ~same)
        age = m["age"]
        dwell = m["dwell"]
        oldraw = raw[:, :, 0]
        oldtyp = typ[:, :, 0]
        anc = m["anchor"]
        # Birth-envelope attainment, independent of the adaptable inner target.
        satisfied = ((v - anc[..., 0]).abs() <= 3) & ok[:, :, 0]
        satisfied = satisfied & (
            (old[:, :, 2] == 0) | (30 * oldraw[..., 0] >= 2 + (anc[..., 1] - 0.25) * v)
        )
        satisfied = satisfied & ((old[:, :, 3] == 0) | (30 * oldraw[..., 1] >= 2))
        satisfied = satisfied & ((oldtyp == 0) | ((4 * oldraw[..., 4] - anc[..., 2]).abs() < 1.2))
        passed = (oldtyp == 4) & (oldraw[..., 6] * 30 < -b["size"][..., 0] * 0.5) & ok[:, :, 0]
        dwell = (dwell + 0.1) * satisfied
        gate = torch.where(oldtyp == 4, passed, dwell >= 0.5).float()
        alt = V[:, :, 1:].masked_fill(~(mask & ~same), 1e4).amin(-1)
        advantage = (V[:, :, 0] - alt).clamp(-4, 4) * allow * ok[:, :, 0]
        ax = advantage if arm == "relative" and test != "noAlt" else z
        evdelta = difference[:, :, 0]
        if arm in ("exec", "direct") or test == "noEvent":
            evdelta = evdelta * 0
        info = torch.stack([age + 0.1, dwell, gate], -1)
        extra = torch.stack([ax, allow.float()], -1)
        event_in = torch.cat([feat[:, :, 0], info, xi.tanh(), normalized[:, :, 0], evdelta, extra], -1)
        if test == "noMarkV":
            feat0 = self.encode(
                torch.cat(
                    [
                        repeat(c),
                        typed,
                        raw,
                        Fvis * 0,
                        torch.cat([raw[..., :4], raw[..., 7:9]], -1),
                        normalized,
                    ],
                    -1,
                ).clamp(-5, 5)
            )
            event_in = torch.cat(
                [feat0[:, :, 0], info, xi.tanh(), normalized[:, :, 0], evdelta * 0, extra], -1
            )
        scores = self.end(event_in) - 1.8
        law = competing(scores, gate, allow)
        if not t or arm == "fresh":
            law = torch.stack([z, z + 1, z], -1)
        elif arm == "pin" or test == "noReset":
            law = torch.stack([z + 1, z, z], -1)
        mark, kind = draw(law, random_slot(0))
        move = kind != 0
        u = random_slot(1)
        yes, _ = draw(renew, u)
        other, _ = draw(replace, u)
        select = torch.cat([mark[..., :1], mark[..., 1:2] * yes + mark[..., 2:] * other], -1)
        if self.training and arm == "discover":
            joint = torch.cat([law[..., :1], law[..., 1:2] * renew, law[..., 2:] * replace], -1)
            self.paths.append((joint, torch.cat([feat, feat[:, :, 1:]], 2)))
        # ST categorical state. Identity is hard, gradient is through sampled feature mixtures.
        selected = core.gather(2, select.argmax(-1)[..., None, None].expand(-1, -1, 1, 5)).squeeze(2)
        m["core"] = selected
        m["age"] = torch.where(move, z, age + 0.1)
        m["dwell"] = torch.where(move, z, dwell)
        anchor = dotw(select, anchors)
        if test != "noNoiseState":
            anchor = anchor + move[..., None] * noise(2, 3).tanh() * x.new_tensor([0.5, 0.05, 0.05])
        if test == "recenter":
            anchor = torch.cat([v[..., None], anchor[..., 1:]], -1)
        anchor = torch.cat([anchor[..., :1].clamp(2, 33), anchor[..., 1:]], -1)
        m["anchor"] = anchor
        xi = mark[..., :1] * xi if arm != "memoryless" else xi * 0
        if test != "noNoiseState":
            xi = xi + move[..., None] * 0.1 * noise(5, 3)
        f = dotw(select, feat)
        state = self.state(f.flatten(0, 1), (mark[..., :1] * m["last"]).flatten(0, 1)).reshape_as(c)
        if arm == "noGRU":
            state = f
        m["last"] = state
        out = self.adapt(torch.cat([state, xi], -1))
        W = self.global_w if arm == "fixed" else out[..., 3:21].unflatten(-1, (3, 6))
        exposure = dotw(select, difference)
        if test == "noExec" or arm == "event":
            exposure = exposure * 0
        shift = (W * exposure[..., None, :]).sum(-1)
        sigma = 0.02 + 0.16 * out[..., 21:].sigmoid()
        dr = out[..., :3] if arm == "direct" else out[..., :3] + shift
        xi = 0.91 * xi + 0.1 * dr.tanh()
        if test not in ("noNoiseState", "noExecution"):
            xi = xi + 0.1**0.5 * sigma * noise(8, 3)
        m["xi"] = xi
        eta = anchor + scale * xi.tanh()
        rel = dotw(select, raw)
        front = selected[..., 2] > 0
        rear = selected[..., 3] > 0
        brake = (2 + eta[..., 1] * v - rel[..., 0] * 30).relu() * front
        boost = (2 - rel[..., 1] * 30).relu() * rear * (brake <= 0)
        wished = (eta[..., 0] - 0.4 * brake + 0.2 * boost).clamp(0, 35)
        accel = k * (wished - v) - d * a + bias
        # Shared bounded nominal branch. Curvature correction follows the bound corridor.
        a0 = (select * best).sum(-1)
        accel = accel + (0.0 if test == "noCtrlV" else 0.2) * a0
        steering = (-0.7 * rel[..., 5] - 0.08 * (rel[..., 4] * 4 - eta[..., 2])) * rel[..., 9]
        nominal = torch.stack([accel / 4, steering], -1).tanh()
        if arm == "direct":
            nominal = nominal + 0.1 * shift[..., :2].tanh()
        add = (
            nominal
            + 0.35
            * self.residual(torch.cat([state, xi, anchor / x.new_tensor([20.0, 2.0, 1.0])], -1)).tanh()
        )
        total = base + active[..., None] * add
        self.weak.append(self.proxy(torch.cat([state, law[..., 1:]], -1)))
        reset = move.float() if t else z
        self.reset.append(reset)
        self.events.append((kind, selected, m["age"], m["dwell"], anchor))
        self.reg.append(
            ((xi.square().mean(-1) + 0.1 * (sigma - 0.08).square().mean(-1)) * active).sum()
            / active.sum().clamp_min(1)
        )
        if self.record:
            label = selected[..., 0]
            effect = (decode(x, total) - decode(x, base))[..., 0]
            diag = [
                reset,
                (kind == 1).float() if t else z,
                (kind == 2).float(),
                m["age"],
                m["dwell"],
                (~ok[:, :, 0]).float(),
                (selected == old).all(-1).float(),
                *[(label == j).float() for j in (1, 2, 3, 4, 5)],
                (select * V).sum(-1),
                dotw(select, delta)[..., 4].abs(),
                exposure.abs().sum(-1),
                shift.abs().sum(-1),
                1 - law[..., 0] if t else z,
                advantage,
                allow.float(),
                (eta - anchor).abs().mean(-1),
                bias,
                k,
                d,
                sigma.mean(-1),
                effect.abs(),
                (total.abs() > 2).float().mean(-1),
            ]
            assert len(diag) == len(METRICS)
            self.diag.append(torch.stack(diag, -1))
        return total


class Flow(WorldModel):
    def __init__(self, arm, h):
        super().__init__("v14_plain", h)
        self.read = mlp(2 * h, 24)
        self.head27 = Kernel(arm)

    def decide(self, x, mask, b, h, anchor=None, prepared=None, memory=None):
        h = self.update(x, mask, b, h)
        geo = geometry(x, mask, b)
        raw = context(x, mask, b, "raw", cache15=geo)
        z = self.context(torch.cat([h, raw], -1))
        a = self.attn(z, z, z, key_padding_mask=~mask, need_weights=False)[0]
        u = torch.cat([z, a], -1)
        base = self.head(u)
        mu = self.head27(x, mask, b, geo[1], self.read(u), base[..., :2], memory)
        log = base[..., 2:].clamp(-3, 1)
        if "ar27" in b:
            innovation = b["ar27"][:, memory["tick"]]
            corr = (
                0.6 * (1 - self.head27.reset[-1])
                if self.head27.test == "arReset"
                else torch.full_like(x[..., 3], 0.6)
            )
            if not memory["tick"]:
                corr = corr * 0
            colored = (
                corr[..., None] * memory.get("prevnoise", innovation)
                + (1 - corr.square()).sqrt()[..., None] * innovation
            )
            memory["prevnoise"] = colored
            mu = mu + log.exp() * colored
        return mu, log, h


def auxiliary(head, q, b):
    # This proxy is separately supervised. A visible front change is not a task label.
    s = q["series"][:, 10:31]
    prior = s[:, :-1]
    nxt = s[:, 1:]
    v = b["valid"][:, 10:31]
    known = (prior >= 0) & (nxt >= 0) & v[:, :-1] & v[:, 1:] & v[:, :1]
    known = known & v[:, 1:].gather(2, (prior - 1).clamp_min(0))
    known[:, :, 0] = False
    target = (prior != nxt).long() * (1 + (nxt > 0).long())
    lp = torch.stack(head.weak, 1).log_softmax(-1)
    ce = -lp.gather(-1, target[..., None]).squeeze(-1)
    loss = 0.05 * (ce * known).sum() / known.sum().clamp_min(1)
    if head.reg:
        loss = loss + 0.001 * torch.stack(head.reg).mean()
    if not head.paths:
        return loss
    # Offline smoother sees only training measurements. Its support is exactly
    # the generative branch set at each sampled state. Auxiliary KL, not an ELBO.
    x = b["x"][:, 10:31]
    inp = torch.stack([x[..., 3] / 20, x[..., 4] / 4, x[..., 5] * 5, v.float()], -1)
    B, T, N, _ = inp.shape
    smooth = head.smoother((inp * v[..., None]).transpose(1, 2).reshape(B * N, T, 4))[0]
    smooth = smooth.reshape(B, N, T, 32).transpose(1, 2)[:, :-1]
    p = torch.stack([item[0] for item in head.paths], 1)
    f = torch.stack([item[1] for item in head.paths], 1)
    h = smooth[..., None, :].expand(*p.shape, 32)
    score = head.posterior(torch.cat([f, h], -1)).squeeze(-1)
    qlog = (p.detach().clamp_min(1e-12).log() + score).masked_fill(p == 0, -1e8).log_softmax(-1)
    prob = qlog.exp()
    kl = (prob * (qlog - p.clamp_min(1e-12).log())).sum(-1)
    rec = (head.reconstruct(f) - inp[:, 1:, :, None, :3]).square().mean(-1)
    return loss + 0.05 * ((0.1 * kl + (prob * rec).sum(-1)) * known).sum() / known.sum().clamp_min(1)
