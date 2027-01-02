"""Outcome-only measurement. Observation ends censor a persistence window."""

from tf21.model import event_targets
from tf29.outcomes import footprint


def continuity(b, q):
    ev, risk, _ = event_targets(q, b, 19)
    ref = b["initial26"]
    x = b["x"][:, 10:31]
    v = b["valid"][:, 10:31]
    good = v.all(1)
    good[:, 0] = False
    old = (ref - 1).clamp_min(0)
    good = good & v.all(1).gather(1, old)
    hit = (ev & risk) & good[:, None]
    load = footprint(x[None], b["size"], ref)[0][0]
    ix = hit.float().argmax(1) + 1

    def at(series, offset):
        return series.gather(1, (ix + offset).clamp(0, 20)[:, None]).squeeze(1)

    here = at(load, 0)
    # Three confirmed, identical successor frames end at ix. Start one tick
    # before that run. Require pressure at each tick including the boundary.
    sustained = here & at(load, -1) & at(load, -2) & at(load, -3)
    was_old = at(q["series"][:, 10:31], -3) == ref
    mask = {}
    fall = hit.any(1) & at(q["series"][:, 10:31], 0).eq(0)
    mask["confirmed_empty"] = fall
    mask["clean_start"] = fall & was_old & at(load, -3)
    mask["replacement"] = hit.any(1) & ~fall
    vals = {
        "at_confirmation": here.float(),
        "continuous_through": sustained.float(),
        "old_before": was_old.float(),
    }
    for k in (3, 5):
        mask[f"observed{k}"] = mask["clean_start"] & (ix + k <= 20)
        mask[f"persist_risk{k}"] = mask[f"observed{k}"] & sustained
        after = sustained
        for j in range(1, k + 1):
            after = after & at(load, j)
        vals[f"continuous_plus{k}"] = after.float()
    return mask, vals
