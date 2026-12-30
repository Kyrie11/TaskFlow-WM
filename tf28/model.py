"""Frozen V27 forward port with explicit null, gain and lifecycle interventions."""

import torch
from torch.nn import functional as F
from tf27.model import Flow, Kernel, draw, dotw, competing, METRICS, mlp, hist, decode
from tf27.resources import catalog, search
from taskflow.model import WorldModel
from .config import OPEN, PAIR
from .pair import PairResponse


class Kernel28(Kernel):
    def __init__(self, variant):
        super().__init__(
            ("hybrid" if variant == "openV" else "geometry")
            if variant in OPEN
            else ("context" if variant in PAIR else variant)
        )
        self.variant = variant
        if variant in PAIR:
            self.pair = PairResponse()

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
            self.audit = []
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
        if test == "noK":
            k = z
        if test == "noD" or self.variant == "slowD0":
            d = z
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
            total = base + u.tanh() * active[..., None]
            if self.variant in PAIR:
                total = total + self.pair(self, x, b, c, current, t)
            return total
        core, mask = catalog(x, valid, b, g)
        if test == "noConflict":
            mask = mask & (core[..., 0] != 4)
        if test == "noGap":
            mask = mask & (core[..., 0] != 2) & (core[..., 0] != 3)
        mask = torch.cat([torch.ones_like(mask[..., :1]), mask[..., 1:]], -1)
        only_open = self.variant in OPEN or test == "onlyOpen"
        if only_open:
            mask = mask.clone()
            mask[:, :, 1:] = False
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
        elif only_open or arm == "pin" or test == "noReset":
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
        # Cancel just the nominal speed restoring term. Keep adaptive offset,
        # stored speed reference, residual features and all other branches intact.
        nominal_speed = v + scale[0] * xi[..., 0].tanh() if self.variant == "center" else eta[..., 0]
        wished = (nominal_speed - 0.4 * brake + 0.2 * boost).clamp(0, 35)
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
            changed = (selected != old).any(-1)
            left = oldtyp > 0
            bound = label > 0
            if t:
                contrary = competing(
                    self.end(torch.cat([event_in[..., :-8], evdelta * 0, extra], -1)) - 1.8, gate, allow
                )
                law_change = (
                    (law - contrary).abs().sum(-1) * 0.5 if not only_open and test == "normal" else z
                )
                self.audit.append(
                    torch.stack(
                        [
                            gate,
                            law[..., 1],
                            law[..., 2],
                            (changed & ~left & bound).float(),
                            (changed & left & ~bound).float(),
                            (changed & left & bound).float(),
                            (move & ~changed).float(),
                            law_change,
                            (move[..., None] * (anchor - anc)).abs()[..., 0],
                            (left & ~ok[:, :, 0]).float(),
                        ],
                        -1,
                    )
                )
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


class Flow28(Flow):
    def __init__(self, variant, h):
        WorldModel.__init__(self, "v14_plain", h)
        self.read = mlp(2 * h, 24)
        self.head27 = Kernel28(variant)
