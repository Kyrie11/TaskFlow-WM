"""Visible-state proposal and finite search. No labels, planned actions or posteriors."""

import torch
from taskflow.features import unit, perp, dot
from taskflow.physics import step


def fetch(y, i):
    # B x M x ... -> B x N x K x ...
    return y[torch.arange(len(y), device=y.device)[:, None, None], i.clamp_min(0)]


def choose(y, i):
    return y.gather(2, i[..., None]).squeeze(-1)


def catalog(x, valid, b, g):
    p = x[..., :2]
    t = g["t"]
    lane = g["lane_id"]
    z = lane * 0
    fr = (g["front_index"] + 1) * (g["front_mask"] & (g["front_gap"] < 65))
    re = (g["rear_index"] + 1) * g["rear_mask"]

    def row(k, l, f=z, r=z, c=z):
        return torch.stack([z + k, l, f, r, c], -1)

    rows = [row(0, z - 1), row(1, lane, fr), row(2, lane, fr, re), row(5, lane)]
    masks = [valid, fr > 0, (fr > 0) & (re > 0), lane >= 0]
    # Closest parallel lane on either side. Unknown legal access is NOT a right of way.
    a = b["lanes"][..., :2]
    d = b["lanes"][..., 2:] - a
    ds = d.norm(dim=-1).clamp_min(0.01)
    u = d / ds[..., None]
    diff = p[:, :, None] - a[:, None]
    off = diff - torch.minimum(dot(diff, u[:, None]).clamp_min(0), ds[:, None])[..., None] * u[:, None]
    lat = -dot(off, perp(t)[:, :, None])
    dist = off.norm(dim=-1)
    ok = (
        b["lane_mask"][:, None]
        & (lane[..., None] != b["lane_ids"][:, None])
        & (dist < 5.5)
        & (dot(t[:, :, None], u[:, None]) > 0.85)
        & (lane[..., None] >= 0)
    )
    along = dot(p[:, None] - p[:, :, None], t[:, :, None])
    for sign in (-1, 1):
        m = ok & (sign * lat > 2.3)
        lid = b["lane_ids"].gather(1, dist.masked_fill(~m, 1e5).argmin(-1))
        same = (lid[:, :, None] == lane[:, None]) & valid[:, None] & (along.abs() < 65)

        def edge(side):
            keep = same & (along * side > 0)
            return (along.abs().masked_fill(~keep, 1e5).argmin(-1) + 1) * keep.any(-1)

        f, r = edge(1), edge(-1)
        rows.append(row(3, lid, f, r))
        masks.append(m.any(-1) & ((f + r) > 0))
    # Pair-matched indexed point on two distinct lanes. No role inferred from distance alone.
    q = b["conflict_lane_ids"]
    delta = b["conflicts"][:, None] - p[:, :, None]
    s = dot(delta, t[:, :, None])
    lat = dot(delta, perp(t)[:, :, None])
    on = (
        (q[:, None] == lane[..., None, None]).any(-1)
        & b["conflict_mask"][:, None]
        & (lane[..., None] >= 0)
        & (s >= -2)
        & (s < 65)
        & (lat.abs() < 7)
    )
    match = on & on[:, :1] & (lane != lane[:, :1])[..., None]
    ci = s.masked_fill(~match, 1e5).argmin(-1)
    if "route27" in b:
        routes = b["route27"]
        for j in range(routes.shape[2]):
            dest = routes[:, :, j, :2] - p
            # Fixed path-pair slot. Do not require either car to be on the final connector yet.
            rows.append(row(4, z - 1, c=z + j + 1))
            masks.append((routes[:, :, j, 4] > 0) & (dot(dest, t) > -2))
    else:
        rows.append(row(4, lane, c=ci + 1))
        masks.append(match.any(-1))
    return torch.stack(rows, 2), torch.stack(masks, 2) & valid[..., None]


def primitive(x, count=8):
    # Vectorized 10 Hz expansion, identical four midpoint substeps and projected endpoint
    # ramps as taskflow.physics.step. Reflection at zero enforces each substep speed floor.
    if count not in (8, 32):
        raise ValueError(count)
    A = x.new_tensor(
        [-4.0, -1.5, 0.0, 1.5] if count == 8 else [-5.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    )
    K = x.new_tensor([0.0, 0.0] if count == 8 else [0.0, -0.022, 0.022, 0.0])
    ac, dk = torch.meshgrid(A, K, indexing="ij")
    dk = dk.flatten()
    cur = x[..., 5, None]
    k = torch.where(torch.arange(len(dk), device=x.device) % len(K) == len(K) - 1, 0.0, cur + dk)
    if count == 8:
        k = torch.where(
            torch.arange(8, device=x.device) % 2 == 0,
            cur,
            cur + x.new_tensor([0, -0.018, 0, 0.018, 0, -0.018, 0, 0.018]),
        )
    a = ac.flatten().expand_as(k)
    start = x[..., None, None, 4:6]
    dest = torch.stack([a, k.clamp(-0.22, 0.22)], -1)[..., None, :]
    j = torch.arange(11, device=x.device, dtype=x.dtype)[:, None] * x.new_tensor([1.0, 0.025])
    u = start + torch.maximum(-j, torch.minimum(j, dest - start))
    u = torch.minimum(x.new_tensor([4.0, 0.22]), torch.maximum(x.new_tensor([-6.0, -0.22]), u))
    # Preserve actual initial state at the first left endpoint.
    u = torch.cat([start.expand_as(u[..., :1, :]), u[..., 1:, :]], -2)
    sub = (torch.arange(4, device=x.device, dtype=x.dtype) + 0.5) / 4
    mid = (u[..., :-1, None, :] + torch.diff(u, dim=-2)[..., None, :] * sub[:, None]).flatten(-3, -2)
    v = x[..., 3, None, None] + (0.025 * mid[..., 0]).cumsum(-1)
    v = v - v.cummin(-1).values.clamp_max(0.0)
    vm = 0.5 * (v + torch.cat([x[..., 3, None, None].expand_as(v[..., :1]), v[..., :-1]], -1))
    dh = 0.025 * vm * mid[..., 1]
    h = x[..., 2, None, None] + dh.cumsum(-1)
    p = x[..., None, None, :2] + (0.025 * vm[..., None] * unit(h - 0.5 * dh)).cumsum(-2)
    return p[..., 3::4, :], v[..., 3::4], h[..., 3::4], u[..., 1:, 0]


def projection(x, b, core):
    # Evaluate each bound lane at the NEW position, keeping its identity fixed.
    lid = core[..., 1]
    a = b["lanes"][..., :2]
    d = b["lanes"][..., 2:] - a
    L = d.norm(dim=-1).clamp_min(0.01)
    t = d / L[..., None]
    q = x[:, :, None, :2] - a[:, None]
    off = q - torch.minimum(dot(q, t[:, None]).clamp_min(0), L[:, None])[..., None] * t[:, None]
    m = (
        (lid[..., None] == b["lane_ids"][:, None, None])
        & b["lane_mask"][:, None, None]
        & (lid[..., None] >= 0)
    )
    dist, i = off.norm(dim=-1)[:, :, None].masked_fill(~m, 1e5).min(-1)
    tangent = fetch(t, i)
    known = (dist < 9) & (dot(tangent, unit(x[..., 2])[:, :, None]) > 0.4)
    tangent = torch.where(known[..., None], tangent, unit(x[..., 2])[:, :, None])
    return tangent, choose_many(dot(off, perp(t)[:, None]), i) * known, known


def choose_many(q, i):
    return q.gather(2, i)


@torch.no_grad()
def search(x, b, valid, core, target, count=8, weights=None):
    # Axes B, vehicle, core, primitive, tick. The same library is used for both forecasts.
    typ, lid, f, r, ci = core.unbind(-1)
    t, lat, known = projection(x, b, core)
    n = perp(t)
    p = x[..., :2]
    v = x[..., 3]
    ego = x[:, 0]
    T = x.new_tensor(list(range(1, 11))) * 0.1
    P, U, H, acc = primitive(x, count)
    y = P - p[:, :, None, None]
    along = dot(y[:, :, None], t[..., None, None, :])
    lateral = dot(y[:, :, None], n[..., None, None, :]) + lat[..., None, None]
    L, W = b["size"].unbind(-1)
    radius = 0.5 * L[:, :, None, None, None]
    pref, headway, offset = target.unbind(-1)
    speed = ((U[:, :, None] - pref[..., None, None]).abs() - 1).relu() / 6
    lane = ((lateral - offset[..., None, None]).abs() - 0.8).relu() / 2 * known[..., None, None]
    effort = 0.04 * (acc.abs() / 4).mean(-1)[:, :, None]
    dt = x.new_tensor([0.2, 0.4, 0.6, 0.8, 1.0])
    # Visible bounded acceleration and curvature, CV reference from the same boundary.
    state = ego
    points = []
    heads = []
    for _ in range(5):
        state = step(state, ego[..., 4:6], dt=0.2, substeps=4)
        points.append(state[:, :2])
        heads.append(state[:, 2])
    vis = torch.stack(points, 1)
    yaw = torch.stack(heads, 1)
    ref = ego[:, None, :2] + unit(ego[:, 2])[:, None] * ego[:, None, 3:4] * dt[:, None]
    if "route27" in b:
        route = b["route27"].gather(2, (ci - 1).clamp_min(0)[..., None].expand(-1, -1, -1, 5))
        zone = route[..., :2]
    else:
        zone = fetch(b["conflicts"], ci - 1)
    zd = zone - p[:, :, None]
    zs = dot(zd, t)
    zm = (ci > 0) & fetch(b["conflict_mask"], ci - 1)
    if "route27" in b:
        zm = (ci > 0) & (route[..., 4] > 0)
    admissible = (
        ((typ == 0) | known | zm)
        & ((f == 0) | fetch(valid, f - 1))
        & ((r == 0) | fetch(valid, r - 1))
        & ((typ != 4) | zm)
    )

    def bound(i):
        a = fetch(x, i - 1)
        q = a[..., :2] + 0.0
        path = q[..., None, :] + unit(a[..., 2])[..., None, :] * a[..., 3, None, None] * dt[:, None]
        return path, a[..., 2], fetch(b["size"], i - 1)

    F = bound(f)
    R = bound(r)
    S = along[..., 1::2]
    sv = U[:, :, None, :, 1::2]
    backprop = weights is not None and weights.requires_grad

    def objective(ep, eh):
        def clearance(i, info, sign):
            path, h, sz = info
            path = torch.where((i == 1)[..., None, None], ep[:, None, None], path)
            head = torch.where((i == 1)[..., None], eh[:, None, None], h[..., None])
            extent = 0.5 * (
                sz[..., 0, None] * dot(unit(head), t[..., None, :]).abs()
                + sz[..., 1, None] * dot(unit(head), n[..., None, :]).abs()
            )
            bumper = (
                sign * (dot(path - p[:, :, None, None], t[..., None, :])[..., None, :] - S)
                - radius
                - extent[..., None, :]
            )
            req = 2 + (
                headway[..., None, None] * sv if sign == 1 else 0.7 * fetch(v, i - 1)[..., None, None]
            )
            return (req - bumper).relu() / 10 * (i > 0)[..., None, None], bumper

        ff, fg = clearance(f, F, 1)
        rr, rg = clearance(r, R, -1)
        # Point occupancy, not a connector polygon. Smooth temporal coincidence cost.
        zego = zone[..., None, :] - ep[:, None, None]
        ze = (dot(zego, unit(eh)[:, None, None]).abs() - 0.5 * L[:, 0, None, None, None]).relu()
        ze = (
            ze
            + (dot(zego, perp(unit(eh))[:, None, None]).abs() - 0.5 * W[:, 0, None, None, None]).relu()
        )
        za = ((S - zs[..., None, None]).abs() - radius).relu() + (
            lateral[..., 1::2] - dot(zd, n)[..., None, None]
        ).abs()
        occ = torch.exp(-ze[..., None, :] - za) * zm[..., None, None]
        # Ego intrusion along any physically close primitive, including unbound recipients.
        sep = (P[..., 1::2, :] - ep[:, None, None]).norm(dim=-1)
        intr = (0.5 * (W + W[:, :1])[:, :, None, None] + 1 - sep).relu() / 3
        base = effort + (0.3 * speed + lane).mean(-1)
        terms = torch.stack([ff, 0.6 * rr, occ, intr[:, :, None].expand_as(ff)], -1)
        with torch.set_grad_enabled(backprop):
            stress = terms.sum(-1) if weights is None else (terms * weights[..., None, None, :]).sum(-1)
            J = base + stress.mean(-1) + 0.5 * stress.amax(-1)
            V = J.amin(-1)
            best_a = choose_many(acc[..., 0], J.argmin(-1)) * admissible
            avg = lambda u: u.mean((-1, -2))
            facts = torch.stack(
                [
                    avg(ff),
                    avg(rr),
                    avg(occ),
                    avg(intr)[:, :, None].expand_as(V),
                    V,
                    (J < 0.25).float().mean(-1),
                ],
                -1,
            )
            return facts * admissible[..., None], best_a

    visf, cmd = objective(vis, yaw)
    reff, _ = objective(ref, ego[:, 2, None].expand(-1, 5))
    with torch.set_grad_enabled(backprop):
        delta = visf - reff
    fin = fetch(x, f - 1)
    rin = fetch(x, r - 1)

    def gap(y, i, s):
        return (s * dot(y[..., :2] - p[:, :, None], t) - 0.5 * (L[:, :, None] + fetch(L, i - 1))) * (
            i > 0
        )

    fg = gap(fin, f, 1)
    rg = gap(rin, r, -1)
    hd = dot(unit(x[..., 2])[:, :, None], n)
    raw = torch.stack(
        [
            fg / 30,
            rg / 30,
            (fin[..., 3] - v[:, :, None]) * (f > 0) / 10,
            (rin[..., 3] - v[:, :, None]) * (r > 0) / 10,
            lat / 4,
            hd,
            zs * zm / 30,
            (f == 1).float(),
            (r == 1).float(),
            known.float(),
            admissible.float(),
        ],
        -1,
    )
    if "route27" in b:
        # Remaining approach distances under local longitudinal progress since the public anchor.
        origin = b["x"][:, 10]
        progress = dot(p - origin[..., :2], unit(origin[..., 2]))
        raw[..., 0] = raw[..., 0] + zm * (route[..., 2] - progress[:, 0, None, None]) / 30
        raw[..., 1] = raw[..., 1] + zm * (route[..., 3] - progress[:, :, None]) / 30
    return raw.clamp(-4, 4), visf, delta, cmd, admissible
