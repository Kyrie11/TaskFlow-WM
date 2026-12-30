"""Path energy, exposure-law sensitivity and observable competing risk metrics."""

import torch


def metrics(h, s, y, B, hit, outcome):
    # Euclidean norm of whole trajectory / sqrt(T), not marginal energy.
    S, _, T = s.shape[:3]

    def norm(x):
        return x[..., :2].square().sum(-1).mean(-2).sqrt()

    score = norm(s - y).mean(0) - sum(norm(s[i] - s[j]) for i in range(S) for j in range(i)) / (
        S * (S - 1)
    )
    vals = dict(path_energy=score)
    if hasattr(h, "forecast"):
        for name, value in zip(
            "pair_abs mix_abs direct_delta_abs delta_used pair_enabled".split(),
            torch.stack(h.impact, 1).unflatten(0, (S, B)).mean((0, 2)).unbind(-1),
        ):
            vals[name] = value
        # Marginalize forecasts over rollout draws (identical at birth by design).
        p = h.forecast.unflatten(0, (S, B)).mean(0)
        vals["head_brier"] = (p[..., -1, :] - outcome[..., :3]).square().sum(-1)
        vals["head_ibs"] = (
            ((1 - p[..., 0]) - hit.float().cummax(1).values.transpose(1, 2)).square().mean(-1)
        )
        vals["head_exit"] = 1 - p[..., -1, 0]
        vals["head_new"] = p[..., -1, 2]
    if h.audit:
        v = torch.stack(h.audit, 1).unflatten(0, (S, B))
        for name, x in zip(
            "gate_rate law_complete law_interrupt enter leave rebind same_renew law_tv anchor_jump stale".split(),
            v.mean((0, 2)).unbind(-1),
        ):
            vals[name] = x
        ids = torch.stack([e[1] for e in h.events], 1)
        rev = (ids[:, 2:] == ids[:, :-2]).all(-1) & (ids[:, 1:-1] != ids[:, 2:]).any(-1)
        vals["aba"] = rev.any(1).float().unflatten(0, (S, B)).mean(0)
        z = torch.stack([e[0] != 0 for e in h.events[1:]], 1)
        vals["any_reset"] = z.any(1).float().unflatten(0, (S, B)).mean(0)
        vals["reset_exit_joint"] = vals["any_reset"] * hit.any(1).float()
    return vals
