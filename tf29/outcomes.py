"""Independent physical proxies on a fixed pair, computed after rollout."""

import torch
from tf28.pair import read_pair
from .resources import surplus


def footprint(paths, size, old):
    # Cross-time matching uses stable panel positions. Measurements only in scoring.
    S, B, T, N, _ = paths.shape
    f = read_pair(
        paths.reshape(-1, N, 6),
        size[None, :, None].expand(S, B, T, N, 2).reshape(-1, N, 2),
        old[None, :, None].expand(S, B, T, N).reshape(-1, N),
    ).reshape(S, B, T, N, 12)
    aligned = (f[..., 4] > 0.9) & (f[..., 1].abs() < 0.65) & (f[..., 0] < 2.0) & (f[..., 9] > 0)
    # Offset projected bumper gap excludes extents. Do not count a longitudinal
    # overlap as a release while the old leader centre remains in front.
    xy = paths[..., :2]
    lead = xy.gather(3, (old - 1).clamp_min(0)[None, :, None, :, None].expand(S, B, T, N, 2))
    along = ((lead - xy) * torch.stack([paths[..., 2].cos(), paths[..., 2].sin()], -1)).sum(-1)
    aligned = aligned & (along >= 0)
    return aligned & (surplus(f) < 0), aligned


def change(z, initial):
    different = z != initial[:, None]
    win = different.unfold(2, 3, 1).all(-1)
    return torch.cat([different[:, :, :2] * False, win], 2).float().cummax(2).values


def timing_gain(cdf, truth):
    """IBS(linear CDF with same endpoint) - IBS(model). Time axis is 1.
    No confirmation is possible before tick 3. Does not use the observed
    endpoint as a predictor. For deterministic heads, not noisy MC estimates.
    """
    ticks = cdf.shape[1]
    ramp = (torch.arange(ticks, device=cdf.device, dtype=cdf.dtype) - 1).relu() / (ticks - 2)
    control = cdf[:, -1:] * ramp[None, :, None]
    return ((control - truth).square() - (cdf - truth).square()).mean(1)


def score(h, b, q, hit, g, y, s, vals):
    B, N = g["all"].shape
    if hasattr(h, "forecast"):
        pred = h.forecast.unflatten(0, (len(s), B)).mean(0)
        vals["timing_gain"] = timing_gain(
            (1 - pred[..., 0]).transpose(1, 2), hit.float().cummax(1).values
        )
    old = b["initial26"]
    visible = b["valid"][:, 10:31].all(1)
    eligible = g["all"] & b["eligible26"] & visible.gather(1, (old - 1).clamp_min(0))
    start, _ = footprint(b["x"][None, :, 10:11], b["size"], old)
    initial = start[0, :, 0]
    obs, aligned = footprint(y[None], b["size"], old)
    draw, _ = footprint(s, b["size"], old)
    target = change(obs, initial)[0]
    cdf = change(draw, initial).mean(0)
    vals["phys_ibs"] = ((cdf - target).square() - cdf * (1 - cdf) / (len(s) - 1)).mean(1)
    vals["phys_end"] = target[:, -1]
    vals["phys_prob"] = cdf[:, -1]
    vals["phys_brier"] = ((cdf - target).square() - cdf * (1 - cdf) / (len(s) - 1))[:, -1]
    if hasattr(h, "pressure_cdf"):
        head = h.pressure_cdf.unflatten(0, (len(s), B)).mean(0).transpose(1, 2)
        vals["phys_timing_gain"] = timing_gain(head, target)
        vals["phys_head_ibs"] = (head - target).square().mean(1)
        vals["phys_head_end"] = head[:, -1]
        vals["phys_gap"] = (head - cdf).abs().mean(1)
    g["pressure_onset"] = eligible & ~initial
    g["pressure_release"] = eligible & initial
    g["physical"] = eligible
    g["two_sided"] = eligible & b["rear_initial29"]
    # post-outcome strata for auditing proxy semantics only
    g["aligned_open"] = eligible & (hit & (q["series"][:, 11:30] == 0) & aligned[0, :, :19]).any(1)
    g["all_open_exits"] = eligible & (hit & (q["series"][:, 11:30] == 0)).any(1)
    if getattr(h, "aux29", []):
        for name, val in zip(
            "bridge_used feasible_prefix delta_norm recovery mass_age complete_mass timeout_mass".split(),
            torch.stack(h.aux29, 1).unflatten(0, (len(s), B)).mean((0, 2)).unbind(-1),
        ):
            vals[name] = val


def physical_loss(h, b):
    # Discrete first-event log likelihood with right censoring.
    old = b["initial26"]
    v = b["valid"][:, 10:31]
    known = v & v.gather(2, (old - 1).clamp_min(0)[:, None].expand_as(v))
    risk = known.long().cumprod(1).bool()[:, 1:] & b["eligible26"][:, None]
    with torch.no_grad():
        tight, _ = footprint(b["x"][None, :, 10:31], b["size"], old)
        target = change(tight[:, :, 1:], tight[0, :, 0])[0]
        before = torch.cat([target[:, :1] * 0, target[:, :-1]], 1)
        risk = risk & (before == 0)
        risk[:, :2] = False
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        h.pressure_logits.transpose(1, 2), target, reduction="none"
    )
    return (risk * loss).sum() / risk.sum().clamp_min(1)
