"""Paired evaluation. All future-conditioned strata are scoring masks only."""

import os

import numpy as np
import pandas as pd
import torch

from taskflow.fast_eval import duplicate
from taskflow.features_v11 import geometry
from taskflow.model import rollout
from taskflow.v14 import initial
from tf21.model import event_targets
from tf22.risk import gaps, key
from tf29.train import batch
from tf30.targets import target
from tf31.clock import continuity
from tf31.probe import project, role

from .model import phase, pressure
from .replay import MODES, Replay


def groups(b, q, mode):
    ref = b["initial26"]
    _, nxt, ok, _, _ = target(b, q, 0, ref)
    full = b["valid"][:, 10:31].all(1)
    mask = full.clone()
    mask[:, 0] = False
    ok = ok & mask
    x = initial(b, 10, mode)
    cv = project(x, False)
    j = role(cv, b)
    old, w = pressure(x, b["size"], ref)
    a, _ = pressure(cv, b["size"], ref)
    c, _ = pressure(cv, b["size"], j)
    alert = (j != ref) | (old != a) | (a != c)
    return {
        "all": mask,
        "risk": mask & full[:, :1],
        "empty": mask & (ref == 0),
        "front": mask & (ref > 0),
        "state": ok,
        "OO": ok & (ref == 0) & (nxt == 0),
        "AA": ok & (ref == nxt) & (ref > 0),
        "entry": ok & (ref == 0) & (nxt > 0),
        "ab": ok & (ref > 0) & (nxt > 0) & (ref != nxt),
        "lost": ok & (ref > 0) & (nxt == 0),
        "other": mask & ~ok,
        "alert": mask & alert,
        "loaded": mask & (old > 0),
        "tight": mask & (w > 0.5),
    }, j


def rows(b, g, vals, name):
    m = torch.stack(list(g.values()), 1).double()
    n = m.sum(-1, keepdim=True)
    scores = (m @ torch.stack(list(vals.values()), -1).double()) / n.clamp_min(1)
    v = torch.cat([n, scores], -1).cpu().numpy()
    if not np.isfinite(v).all():
        raise ValueError("nonfinite panel")
    records = []
    for sid, scene in zip(b["sid"], v):
        for panel, r in zip(g, scene):
            if r[0] > 0:
                records.append([key(sid), name, panel, *r])
    return pd.DataFrame(records, columns=["key", "model", "group", "actors", *vals])


def outcomes(b, q):
    g, v = continuity(b, q)
    ev, risk, _ = event_targets(q, b, 19)
    hit = ev & risk
    ix = hit.float().argmax(1) + 1
    ref = b["initial26"]
    old = (ref - 1).clamp_min(0)

    def gather(z, i):
        return z.gather(1, i[:, None]).squeeze(1)

    # At a given event time gather the two lanes from that same scene frame.
    # Different receivers can have different event times.
    receiver = []
    former = []
    for t in range(11, 30):
        meta = geometry(b["x"][:, t], b["valid"][:, t], b)[1]
        receiver.append(meta["lane_id"])
        former.append(meta["lane_id"].gather(1, old))
    x = torch.stack(receiver, 1)
    y = torch.stack(former, 1)
    i, j = gather(x, ix - 1), gather(y, ix - 1)
    v.update(
        lane_missing=((i < 0) | (j < 0)).float(),
        different_lane=((i >= 0) & (j >= 0) & (i != j)).float(),
        same_lane=((i >= 0) & (i == j)).float(),
    )
    g["loaded_empty"] = g["confirmed_empty"] & v["at_confirmation"].bool()
    # Pressure after role loss can include re-entry. Count strictly empty sequences separately.
    for n in (3, 5):
        avail = g["persist_risk" + str(n)]
        remains = avail.clone()
        for k in range(1, n + 1):
            remains &= gather(q["series"][:, 10:31], (ix + k).clamp_max(20)).eq(0)
        g["stays_empty" + str(n)] = remains
        v["stays_absent" + str(n)] = remains.float()
    tab = rows(b, g, v, "clock")
    for n in ("3", "5"):
        tab.loc[
            ~tab.group.str.endswith(n), ["continuous_plus" + n, "stays_absent" + n]
        ] = np.nan
    return tab


def motion(b, q, paths, S, B, g, name, head, cv):
    y = b["x"][:, 11:31]
    x = paths.unflatten(0, (S, B))

    def norm(z):
        return z[..., :2].square().sum(-1).mean(-2).sqrt()

    pe = norm(x - y).mean(0) - sum(
        norm(x[i] - x[j]) for i in range(S) for j in range(i)
    ) / (S * (S - 1))
    v = {
        "path": pe,
        "late": (x[:, :, -5:, :, 3] - y[:, -5:, :, 3]).abs().mean((0, 2)),
        "jerk": (x[:, :, 1:, :, 4] - x[:, :, :-1, :, 4]).abs().mean((0, 2)) * 10,
        "speed_sd": x[:, :, -1, :, 3].std(0),
    }
    truth = y.cpu().numpy()
    size = b["size"].cpu().numpy()
    valid = g["all"].cpu().numpy()[:, 1:]

    def margin(p):
        return np.where(valid, gaps(truth, p, size), 1e4).min(1)

    z = np.stack([margin(a) for a in x.cpu().numpy()])
    obs = margin(truth)
    near = (z <= 2).mean(0)
    for k, a in {
        "near_brier": (near - (obs <= 2)) ** 2 - near * (1 - near) / (S - 1),
        "cost": abs(np.maximum(2 - z, 0).mean(0) - np.maximum(2 - obs, 0)),
    }.items():
        v[k] = torch.as_tensor(a, device=y.device)[:, None].expand_as(pe)
    if hasattr(head, "blocks"):
        _, _, ptr, p, _, _, w = head.blocks[0]

        def avg(t):
            return t.unflatten(0, (S, B)).mean(0)

        ptr = avg(ptr)
        nxt = q["series"][:, 15].clamp_min(0)
        v["ptr_brier"] = (
            1 + ptr.square().sum(-1) - 2 * ptr.gather(-1, nxt[..., None]).squeeze(-1)
        )
        v["ptr_top1"] = (ptr.argmax(-1) == nxt).float()
        v["support"] = (ptr.gather(-1, nxt[..., None]).squeeze(-1) > 0).float()
        true = phase(b["x"][:, 15, :, 3] - b["x"][:, 10, :, 3])
        p = avg(p)
        v["phase_brier"] = (
            1 + p.square().sum(-1) - 2 * p.gather(-1, true[..., None]).squeeze(-1)
        )
        if head.scalars:
            # The continuous head has no calibrated categorical forecast.
            del v["phase_brier"]
        for label, guess in (
            ("keep", b["initial26"]),
            ("cv", cv),
        ):
            hit = (guess == nxt).float()
            v[label + "_top1"] = hit
            v[label + "_brier"] = 2 * (1 - hit)
            v["vs_" + label] = v["ptr_brier"] - v[label + "_brier"]
        v["strength"] = avg(w)
        v["corr"] = avg(torch.stack(head.steps, 1).mean(1))
        v["refresh"] = avg(
            torch.stack([item[5] for item in head.blocks[1:]], 1).mean(1)
        )
    if hasattr(head, "inadmissible") and name in MODES:
        v["invalid"] = (
            torch.stack(head.inadmissible, 1).float().unflatten(0, (S, B)).mean((0, 2))
        )
    df = rows(b, g, v, name)
    df.loc[df.group != "risk", ["cost", "near_brier"]] = np.nan
    if "support" in df:
        df.loc[
            ~df.group.isin(["state", "OO", "AA", "entry", "ab", "lost"]),
            [
                "ptr_top1",
                "ptr_brier",
                "support",
                "cv_top1",
                "keep_top1",
                "cv_brier",
                "keep_brier",
                "vs_keep",
                "vs_cv",
            ],
        ] = np.nan
    return df


TOL = 1e-3


def audit_paths(paths, reference, mode, batch_id, sids, omit):
    """Audit the entire draw bank, including the monitor and inactive slots."""
    diff = (paths - reference).abs()
    if diff.ndim != 4 or paths.shape != reference.shape or diff.size(-1) != 6:
        raise ValueError("unexpected replay shape")
    maxima = diff.amax(dim=(0, 1, 2)).cpu().numpy()
    if not np.isfinite(maxima).all() or maxima.max() > TOL:
        a = diff.cpu().numpy()
        bad = ~np.isfinite(a) | (a > TOL)
        first = int(np.flatnonzero(bad.any(axis=(0, 2, 3)))[0])
        draw, tick, actor, dim = np.unravel_index(
            np.where(np.isfinite(a), a, np.inf).argmax(), a.shape
        )
        sample, scene = divmod(int(draw), len(sids))
        sid = key(sids[scene])
        raise RuntimeError(
            f"tape fidelity failed: mode={mode} batch={batch_id} "
            f"first_bad_step={first + 1} max={a[draw, tick, actor, dim]} "
            f"worst_step={tick + 1} key={sid} monitor={sid in omit} "
            f"draw={sample} actor={actor} state={STATE[dim]} "
            f"max_by_state={maxima.tolist()} tol={TOL}. Do not interpret this intervention."
        )
    return maxima


STATE = ("x", "y", "yaw", "speed", "accel", "curvature")


def legacy_diagnostic(net, d, noise, refs, batch_id, sids, omit):
    """Compare old replay on exactly the same events, draws and controls.

    Only log old errors. No original implementation output enters the scores.
    Instantiate on CPU without consuming the experiment's random stream.
    """
    from .legacy_replay import ReplayKernel

    head = net.head27
    with torch.random.fork_rng(devices=[]):
        legacy = ReplayKernel("hybrid")
    legacy.load_state_dict(head.state_dict())
    legacy.to(noise.device).eval()
    legacy.tape = head.tape
    try:
        net.head27 = legacy
        for mode, reference in refs.items():
            legacy.test = mode
            result = rollout(net, d, 10, 20, noise=noise)["x"]
            error = float((result - reference).abs().amax().item())
            if not np.isfinite(error):
                raise RuntimeError(f"nonfinite legacy diagnostic {mode} {batch_id}")
            row = head.legacy_checks[mode]
            row["batches"] += 1
            if error > row["maximum"]:
                row.update(maximum=error, batch=batch_id)
            if error > TOL:
                row["failed_batches"] += 1
                try:
                    audit_paths(result, reference, mode, batch_id, sids, omit)
                except RuntimeError as exc:
                    print("DIAGNOSTIC ONLY, original V32:", exc, flush=True)
    finally:
        net.head27 = head


@torch.no_grad()
def evaluate(net, loader, arm, omit, smoke=False):
    net.eval()
    h = net.head27
    h.record = False
    dev = next(net.parameters()).device
    rng = torch.Generator(device=dev).manual_seed(17)
    other = torch.Generator(device=dev).manual_seed(2601)
    tabs = []
    checks = {k: [] for k in ("none", "both")}
    compare_old = isinstance(net, Replay) and os.getenv("TF32_DIAG_OLD") == "1"
    if compare_old:
        h.legacy_checks = {
            k: {"maximum": 0.0, "batch": None, "batches": 0, "failed_batches": 0}
            for k in checks
        }
    for batch_id, raw in enumerate(loader):
        b, q = batch(net, raw)
        if arm == "clock":
            tabs.append(outcomes(b, q))
        else:
            g, cv = groups(b, q, net.mode)
            B, N = g["all"].shape
            S = 8
            d = duplicate(b, S)
            noise = (
                torch.randn((S, B, 20, N, 2), device=dev, generator=rng) * 0.5
            ).flatten(0, 1)
            d["rnd27"] = torch.rand(S * B, 20, N, 2, device=dev, generator=other)
            d["eps27"] = torch.randn(S * B, 20, N, 11, device=dev, generator=other)
            if isinstance(net, Replay):
                orig = net.record_choices(d, noise)
                h.test = "noReset"
                fixed = rollout(net, d, 10, 20, noise=noise)["x"]
                if compare_old:
                    legacy_diagnostic(
                        net,
                        d,
                        noise,
                        {"none": fixed, "both": orig},
                        batch_id,
                        b["sid"],
                        omit,
                    )
                # Fail before scoring the other interventions on a bad batch.
                for test in (*checks, *(m for m in MODES if m not in checks)):
                    h.test = test
                    paths = rollout(net, d, 10, 20, noise=noise)["x"]
                    if test in ("none", "both"):
                        tgt = orig if test == "both" else fixed
                        checks[test].append(
                            audit_paths(paths, tgt, test, batch_id, b["sid"], omit)
                        )
                    tabs.append(motion(b, q, paths, S, B, g, test, h, cv))
            else:
                h.test = "normal"
                paths = rollout(net, d, 10, 20, noise=noise)["x"]
                tabs.append(motion(b, q, paths, S, B, g, arm, h, cv))
                if arm == "soft" and (omit or smoke):
                    # Validation only. Preserve the checkpoint and the draw bank.
                    try:
                        for alt in ("instant", "blind", "product", "fixed", "cv"):
                            h.response.arm = alt
                            y = rollout(net, d, 10, 20, noise=noise)["x"]
                            tabs.append(motion(b, q, y, S, B, g, "soft:" + alt, h, cv))
                    finally:
                        h.response.arm = arm
        if smoke:
            break
    df = pd.concat(tabs, ignore_index=True)
    df = df[~df.key.isin(omit)]
    if df.duplicated(["model", "key", "group"]).any():
        raise ValueError("duplicate panel")
    err = 0.0
    if isinstance(net, Replay):
        if set(df.model) != set(MODES):
            raise ValueError("incomplete replay modes")
        panels = [
            d.set_index(["group", "key"]).actors.sort_index()
            for _, d in df.groupby("model")
        ]
        for panel in panels[1:]:
            pd.testing.assert_series_equal(panels[0], panel)
        h.fidelity_checks = {}
        for mode, batches in checks.items():
            peak = np.stack(batches).max(0)
            h.fidelity_checks[mode] = {
                "batches": len(batches),
                "maximum": float(peak.max()),
                "by_state": dict(zip(STATE, peak.tolist())),
            }
            err = max(err, float(peak.max()))
        print("independent replay checks", h.fidelity_checks, flush=True)
        if compare_old:
            print("DIAGNOSTIC ONLY, original V32:", h.legacy_checks, flush=True)
    return df, err
