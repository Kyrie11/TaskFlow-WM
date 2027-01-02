"""Forecast from an 11-frame prefix. No target, logged ego request or test fitting."""

import torch
import torch.nn.functional as F

from taskflow.fast_eval import duplicate
from taskflow.features_v11 import geometry
from taskflow.model import rollout
from taskflow.v14 import initial
from tf28.pair import read_pair
from tf30.model import factor
from tf30.targets import joint_label


def prefix(b):
    # Materialize short tensors instead of handing a full track to the policy.
    return {
        k: (v[:, :11].clone() if k in ("x", "valid") else v)
        for k, v in b.items()
        if k
        in (
            "x",
            "valid",
            "ids",
            "size",
            "lanes",
            "lane_ids",
            "lane_mask",
            "lane_s",
            "conflicts",
            "conflict_mask",
            "conflict_lane_ids",
            "initial26",
            "stable26",
            "eligible26",
            "past_front29",
            "sid",
        )
    }


def role(x, b):
    g = geometry(x, b["valid"][:, 10], b)[1]
    return torch.where(
        g["front_mask"] & (g["front_gap"] <= 60), g["front_index"] + 1, 0
    ).masked_fill(~g["lane_ok"], -1)


def project(x, accelerated):
    # Tangent projection at half a second, with a stop at zero.
    v = x[..., 3].clamp_min(0)
    a = x[..., 4].clamp(-6, 3) if accelerated else torch.zeros_like(v)
    t = torch.where(a < 0, (v / (-a).clamp_min(1e-6)).clamp_max(0.5), 0.5)
    ds = t * (v + 0.5 * t * a)
    h = x[..., 2]
    y = x.clone()
    y[..., :2] += ds[..., None] * torch.stack((h.cos(), h.sin()), -1)
    y[..., 3] = (v + t * a).clamp_min(0)
    return y


def effect(p, u):
    # Last indices: role, load, command. Works with zero-probability roles.
    mass = p.sum(-1)
    q = p[..., 1] / mass.clamp_min(1e-12)
    v = u[..., 1, :] - u[..., 0, :]

    def spread(t):
        m = mass[..., None]
        return (m * (t - (m * t).sum(-2, keepdim=True)).square()).sum((-2, -1)).sqrt()

    sq, sv = spread(q[..., None]), spread(v)
    diff = 0.12 * ((p - factor(p))[..., None] * u).sum((-3, -2))
    return {
        "role_gini": 1 - mass.square().sum(-1),
        "q_sd": sq,
        "expert_sd": sv,
        "delta": diff.norm(dim=-1),
        "bound": 0.12 * sq * sv,
        "dep_tv": 0.5 * (p - factor(p)).abs().sum((-1, -2)),
    }


def distribution(y, b, ref):
    """One entry per predicted path. Keep unknown role and old load distinct."""
    n = y.shape[1]
    j = role(y, b)
    _, a, c = joint_label(y, b["size"], ref, j)
    k = torch.where(j < 0, 3, torch.where(j == 0, 1, torch.where(j == ref, 0, 2)))
    law = F.one_hot(4 * k + 2 * a.long() + c.long(), 16).to(y)
    identity = F.one_hot(torch.where(j < 0, n + 1, j), n + 2).to(y)
    return identity, law


@torch.no_grad()
def predict(latent, net, b, rng, samples=8):
    if (
        b["x"].size(1) != 11
        or b["valid"].size(1) != 11
        or b["past_front29"].size(1) != 11
    ):
        raise ValueError("prefix required")
    x = initial(b, 10, net.mode)
    B, N = x.shape[:2]
    ref = b["initial26"]
    zero = x.new_zeros((B, 5, 2))
    h = net.head27
    captured = []
    handles = [
        mod.register_forward_hook(lambda m, i, o: captured.append(o))
        for mod in (h.adapter.encoder, h.adapter.control)
    ]
    try:
        rollout(net, b, 10, 1, ego_actions=zero)
    finally:
        for handle in handles:
            handle.remove()
    _, ptr, p, _ = h.history30[0]
    enc, u = captured
    diag = effect(p, u.tanh().unflatten(-1, (3, 2, 2)))
    d = duplicate(b, samples)
    count = B * samples

    def normal(*shape):
        return torch.randn(count, *shape, device=x.device, generator=rng)

    d["rnd27"] = torch.rand(count, 5, N, 2, device=x.device, generator=rng)
    d["eps27"] = normal(5, N, 11)
    y = rollout(
        latent,
        d,
        10,
        5,
        noise=0.5 * normal(5, N, 2),
        ego_actions=zero.repeat(samples, 1, 1),
    )["x"][:, -1]

    def avg(z):
        return z.unflatten(0, (samples, B)).mean(0)

    ids, law = map(avg, distribution(y, d, d["initial26"]))
    # Same path support and physical observations for every downstream readout.
    cv, ca = project(x, False), project(x, True)
    ic, lc = distribution(cv, b, ref)
    ia, la = distribution(ca, b, ref)
    same = F.one_hot(ref.clamp_min(0), N + 2).to(x)
    forecasts = {
        "keep": same,
        "cv": ic,
        "ca": ia,
        "pointer": F.pad(ptr, (0, 1)),
        "paths": ids,
    }
    _, p0, _ = joint_label(x, b["size"], ref, ref)
    _, pc, cc = joint_label(cv, b["size"], ref, role(cv, b))
    flag = (role(cv, b) != ref) | (p0 != pc) | (pc != cc)
    # Rows same, open, new, unknown. Columns neither, selected only, old only, both.
    j = law.unflatten(-1, (4, 4))
    union = torch.stack((j[..., 0], j[..., 1:].sum(-1)), -1)
    common = torch.cat(
        [enc.tanh(), read_pair(x, b["size"], ref), x[..., 3:], lc, la, avg(y[..., 3:])],
        -1,
    )
    # A full-probability table and its product projection have identical inputs,
    # dimensions and marginals. The OR representation has fewer parameters.
    feats = {"base": common}
    for tag, a in (("union", union), ("split", j)):
        for suffix, value in (("joint", a), ("prod", factor(a))):
            feats[tag + "_" + suffix] = torch.cat((common, value.flatten(-2)), -1)
    # Keep all valid support cells. Erase only WHICH object carries a single
    # active pressure on an occupied-to-different-occupied transfer.
    blind = j.clone()
    cells = j[..., 2, 1:3]
    blind[..., 2, 1:3] = torch.where(
        (ref > 0)[..., None], cells.mean(-1, keepdim=True), cells
    )
    feats["blind"] = torch.cat((common, blind.flatten(-2)), -1)
    # Grounded map predicates are never required to expire when a role changes.
    diag.update(
        unknown=ids[..., -1],
        old_prob=j[..., 2:].sum((-1, -2)),
        new_prob=j[..., [1, 3]].sum((-1, -2)),
        change_prob=1 - (ids * same).sum(-1),
        cv_switch=flag.float(),
    )
    return forecasts, feats, diag, flag
