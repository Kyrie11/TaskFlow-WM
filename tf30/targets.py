"""Offline labels. The first-contact forecast and +5 tick state are distinct."""

import torch
import torch.nn.functional as F
from tf21.model import event_targets
from tf29.outcomes import footprint
from tf28.pair import supervise
from .model import factor


def joint_label(x, size, ref, nxt):
    # x: [B,N,6]. Pressure can outlive a lane-ID change.
    def pressure(index):
        return footprint(x[None, :, None], size, index)[0][0, :, 0]

    old = pressure(ref)
    new = pressure(nxt)
    role = torch.where(nxt == 0, 1, torch.where(nxt == ref, 0, 2))
    return 2 * role + (old | new).long(), old, new


def target(b, q, t, ref):
    nxt = q["series"][:, 15 + t]
    known = b["valid"][:, 10 : 16 + t].all(1)
    ok = known & (ref >= 0) & (nxt >= 0)
    ok = ok & ((ref <= 0) | known.gather(1, (ref - 1).clamp_min(0)))
    ok = ok & ((nxt <= 0) | known.gather(1, (nxt - 1).clamp_min(0)))
    ok[:, 0] = False
    label, old, new = joint_label(b["x"][:, 15 + t], b["size"], ref, nxt)
    return label, nxt, ok, old, new


def mean(v, w):
    return (v * w).sum() / w.sum().clamp_min(1)


def objective(h, b, q):
    losses = []
    # Match scene outcomes to the current rollout reference without teacher-forcing the policy.
    for t in (0, 5, 10, 15):
        ref, ptr, joint, _ = h.history30[t]
        y, nxt, mask, _, _ = target(b, q, t, ref)
        ptr_loss = -ptr.gather(-1, nxt.clamp_min(0)[..., None]).squeeze(-1).clamp_min(1e-8).log()
        loss = -joint.flatten(-2).gather(-1, y[..., None]).squeeze(-1).clamp_min(1e-8).log()
        losses.append(mean(loss + 0.5 * ptr_loss, mask))
    ev, risk, vis = event_targets(q, b, 19)
    observed = (ev & risk).float().cummax(1).values
    pred = (1 - h.forecast[..., 0]).transpose(1, 2)
    ibs = mean((pred - observed).square(), vis | (observed > 0))
    return 0.08 * torch.stack(losses).mean() + 0.1 * supervise(h, q, b) + 0.12 * ibs


def add_scores(h, b, q, g, vals, s, series, hit):
    S, B, _, N, _ = s.shape
    ref = b["initial26"]
    y, nxt, ok, old, new = target(b, q, 0, ref)
    ok = ok & g["all"]
    # Fixed labels and denominators shared by all arms including the latent baseline.
    g["state5"] = ok
    g["handoff5"] = ok & (nxt > 0) & (ref != nxt)
    g["entry5"] = ok & (nxt > 0) & (ref == 0)
    g["lost5"] = ok & (nxt == 0) & (ref > 0)
    g["pressure5"] = ok & old
    g["prefix_open"] = ok & (ref == 0)
    g["prefix_front"] = ok & (ref > 0)
    g["dual5"] = ok & old & new & (ref != nxt)
    truth = F.one_hot(y, 7).float()
    sim = series[:, 4]
    lbl, _, _ = joint_label(
        s[:, :, 4].flatten(0, 1), b["size"].repeat(S, 1, 1), ref.repeat(S, 1), sim
    )
    sim_prob = F.one_hot(torch.where(sim < 0, 6, lbl), 7).float().unflatten(0, (S, B)).mean(0)
    vals["joint_mc"] = ((sim_prob - truth).square() - sim_prob * (1 - sim_prob) / (S - 1)).sum(-1)
    # Every trajectory model gets a factual identity score, with unknown as an extra class.
    sims = F.one_hot(torch.where(sim < 0, N + 1, sim), N + 2).float().unflatten(0, (S, B)).mean(0)
    target_id = F.one_hot(nxt.clamp_min(0), N + 2)
    vals["id_mc"] = ((sims - target_id).square() - sims * (1 - sims) / (S - 1)).sum(-1)
    vals["id_top1"] = (sims.argmax(-1) == nxt).float()
    vals["old_load"] = old.float()
    vals["new_load"] = new.float()
    vals["role_changed"] = (ref != nxt).float()
    # Pressure at confirmation of recorded open exits, not just initial proximity.
    pressure, _ = footprint(b["x"][None, :, 11:30], b["size"], ref)
    vals["open_still_loaded"] = (hit & (q["series"][:, 11:30] == 0) & pressure[0]).any(1).float()
    if hasattr(h, "history30"):
        _, ptr, p, _ = h.history30[0]
        ptr = ptr.unflatten(0, (S, B)).mean(0)
        p = p.unflatten(0, (S, B)).mean(0)
        vals["joint_head"] = (p.flatten(-2) - truth[..., :6]).square().sum(-1)
        vals["dep_gain"] = (factor(p).flatten(-2) - truth[..., :6]).square().sum(-1) - vals[
            "joint_head"
        ]
        vals["joint_gap"] = (p.flatten(-2) - sim_prob[..., :6]).abs().sum(
            -1
        ) * 0.5 + 0.5 * sim_prob[..., 6]
        vals["ptr_brier"] = (ptr - F.one_hot(nxt.clamp_min(0), N + 1)).square().sum(-1)
        vals["ptr_top1"] = (ptr.argmax(-1) == nxt).float()
        vals["ptr_top3"] = (ptr.topk(min(3, N + 1), -1).indices == nxt[..., None]).any(-1).float()
        vals["pressure_prob"] = p[..., 1].sum(-1)
        vals["pressure_obs"] = (old | new).float()
        vals["carry_used"] = (
            torch.stack([x[3] > 0 for x in h.history30], 1)
            .unflatten(0, (S, B))
            .float()
            .mean((0, 2))
        )
