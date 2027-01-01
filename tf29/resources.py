"""Tangent-frame gap diagnostics. Longitudinal search is a proxy, never a certificate."""

import torch
from tf28.pair import read_pair


def group_features(x, size, front, rear):
    lead = read_pair(x, size, front)
    back = read_pair(x, size, rear)
    # Both use the receiver's tangent. The rear bumper gap is -displacement minus extents.
    j = (rear - 1).clamp_min(0)
    ids = torch.arange(len(x), device=x.device)[:, None]
    r = x[ids, j]
    dx, dy = (x[..., :2] - r[..., :2]).unbind(-1)
    angle = r[..., 2] - x[..., 2]
    rg = (
        dx * x[..., 2].cos()
        + dy * x[..., 2].sin()
        - 0.5
        * (size[..., 0] + size[ids, j, 0] * angle.cos().abs() + size[ids, j, 1] * angle.sin().abs())
    )
    rr = torch.stack([rg / 30, back[..., 2], back[..., 5], back[..., 8], back[..., 9]], -1)
    # Rear projections still need receiver speed if the front disappeared.
    lead = torch.cat([lead[..., :6], (x[..., 3:4] / 20).clamp(0, 4), lead[..., 7:11]], -1)
    return lead, rr.clamp(-4, 4) * (rear > 0)[..., None]


def distance(v, a, t):
    # Constant acceleration until a full stop, no reversing.
    u = torch.where(a < 0, torch.minimum(t, v / (-a).clamp_min(1.0e-6)), t)
    return v * u + 0.5 * a * u.square()


def opportunities(f, r):
    # Inputs are exactly the normalized slots of the joint baseline.
    # Preserve feasibility over a prefix with the SAME action at every checkpoint.
    v = f[..., 6, None, None] * 20
    t = f.new_tensor([0.5, 1.0, 1.5])
    a = f.new_tensor([-3.0, -1.5, 0.0, 1.5])[..., None]
    pos = distance(v, a, t)
    speed = (v + a * t).relu()

    def read(u):
        return u[..., None, None]

    vf = (v + 10 * read(f[..., 2])).relu()
    vr = (v + 10 * read(r[..., 1])).relu()
    af = 4 * read(f[..., 5])
    ar = 4 * read(r[..., 2])

    def costs(reference):
        cf = af * (1 - read(f[..., 8])) if reference else af
        cr = ar * (1 - read(r[..., 3])) if reference else ar
        sf = 30 * read(f[..., 0]) + distance(vf, cf, t) - pos - 2 - 1.2 * speed
        sr = 30 * read(r[..., 0]) + pos - distance(vr, cr, t) - 2 - 0.7 * (vr + cr * t).relu()
        fc = (-sf).relu() * read(f[..., 9])
        rc = (-sr).relu() * read(r[..., 4])
        stress = (fc + rc) / 10
        feasible = (stress <= 0).float().cumprod(-1).mean(-2)
        j = stress.mean(-1) + 0.5 * stress.amax(-1) + 0.025 * a[:, 0].square()
        best = j.amin(-1)
        gain = j[..., 2] - best
        result = torch.cat(
            [
                feasible,
                best[..., None],
                gain[..., None],
                fc.mean((-2, -1))[..., None] / 10,
                rc.mean((-2, -1))[..., None] / 10,
            ],
            -1,
        )
        return result

    vis = costs(False)
    known = (f[..., 9:10] + r[..., 4:5]) > 0
    return vis.clamp(0, 5) * known, (vis - costs(True)).clamp(-3, 3) * known


def transition(prior, prev_slack, slack, switch, valid, no_deadline=False):
    """Analytic finite-state filter with M and R[age=0..14].
    At a reached boundary first move mass, then condition on a binary
    observed slack sign. Unknown/inactive fronts carry no episode.
    """
    maintain = prior[..., 0]
    reach = prior[..., 1:]
    birth = switch | (prior.sum(-1) == 0)
    # R goal: two attained samples at >= 0.5m surplus, 0.3--1.5s after birth.
    due = torch.arange(1, 16, device=prior.device)
    attained = ((slack >= 0.5) & (prev_slack >= 0.5))[..., None] & (due >= 3)
    finish = reach * attained
    remaining = reach - finish
    fail = remaining[..., -1] if not no_deadline else maintain * 0
    renew = maintain * 0.08
    # Timeout changes the predicate to maintain, permitting a later new recovery.
    m = maintain - renew + finish.sum(-1) + fail
    r = torch.cat([renew[..., None], remaining[..., :-1]], -1)
    if no_deadline:
        r = torch.cat([r[..., :-1], r[..., -1:] + remaining[..., -1:]], -1)
    advance = torch.cat([m[..., None], r], -1)
    init = torch.zeros_like(prior)
    init[..., 0] = 0.5
    init[..., 1] = 0.5
    advance = torch.where(birth[..., None], init, advance)
    elapsed = (~birth) & valid
    obs = torch.where(slack < 0, 0.8, 0.2)
    post = torch.cat(
        [advance[..., :1] * (1 - obs[..., None]), advance[..., 1:] * obs[..., None]], -1
    )
    post = post / post.sum(-1, keepdim=True).clamp_min(1.0e-8)
    return post * valid[..., None], finish.sum(-1) * elapsed, fail * elapsed


def surplus(features):
    return features[..., 0] * 30 - 2.0 - 1.2 * features[..., 6] * 20


def filter_step(memory, x, b, front, lead, t, test):
    # At the left edge unknown recovery age is uniform given R. No historical
    # geometry after index 10 is read. An identity change creates a fresh prior.
    if t == 0:
        old = b["past_front29"][:, 0]
        st = read_pair(b["x"][:, 0], b["size"], old)
        prev = surplus(st)
        u = torch.where(prev < 0, 0.8, 0.2)
        p = (
            torch.cat([(1 - u)[..., None], u[..., None].expand(*old.shape, 15) / 15], -1)
            * (old > 0)[..., None]
        )
        for k in range(1, 11):
            new = b["past_front29"][:, k] if k < 10 else front
            now = surplus(read_pair(b["x"][:, k], b["size"], new)) if k < 10 else surplus(lead)
            p, _, _ = transition(p, prev, now, old != new, new > 0, test == "noDeadline")
            old, prev = new, now
        if test == "newAge":
            p, _, _ = transition(p * 0, prev, prev, old != front, front > 0)
        done = fail = prev * 0
    else:
        prior, old, last = memory["filter29"]
        prev = surplus(lead)
        p, done, fail = transition(prior, last, prev, front != old, front > 0, test == "noDeadline")
    memory["filter29"] = (p, front, prev)
    ages = torch.arange(15, device=p.device, dtype=p.dtype)
    return torch.stack([p[..., 1:].sum(-1), (p[..., 1:] * ages).sum(-1) / 15, done, fail], -1)
