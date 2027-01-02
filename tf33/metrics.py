"""Only scoring functions access labels. Outcomes never define the control gate."""

import pandas as pd
import torch

from taskflow.model import rollout
from tf21.model import event_targets
from tf22.risk import key
from tf29.outcomes import footprint
from tf29.train import batch
from tf31.clock import continuity
from tf31.probe import prefix
from tf32.metrics import groups, rows

from .loss import draw, margins
from .model import MODES, pairs


def panels(b, q, mode):
    g, _ = groups(b, q, mode)
    j = b["initial26"]
    valid = b["valid"][:, 10:31].all(1)
    old = (j - 1).clamp_min(0)
    # Recheck at the actual recorded state for the outcome measurement.
    g["dur"] = (
        g["all"]
        & valid.gather(1, old)
        & footprint(b["x"][None, :, 10:11], b["size"], j)[0][0, :, 0]
    )
    g["follower"] = g["tight"] & (j == 1)
    masks, _ = continuity(b, q)
    g["exit0"] = masks["confirmed_empty"]
    g["through5"] = masks["persist_risk5"]
    return {
        k: g[k]
        for k in (
            "all",
            "tight",
            "loaded",
            "follower",
            "alert",
            "OO",
            "entry",
            "lost",
            "ab",
            "exit0",
            "through5",
            "dur",
            "risk",
        )
    }


def audit_clock(b, q):
    masks, _ = continuity(b, q)
    ev, risk, _ = event_targets(q, b, 19)
    j = b["initial26"]
    idx = (j - 1).clamp_min(0)
    time = (ev & risk).float().argmax(1) + 1

    def pick(x):
        return x.gather(-1, idx[..., None]).squeeze(-1)

    def at(x, t):
        return x.gather(1, (time + t).clamp(0, 20)[:, None]).squeeze(1)

    strict = []
    centered = []
    recovered = []
    loaded = []
    for t in range(10, 31):
        x = b["x"][:, t]
        w, _, ok, overlap, slack = pairs(x, b["size"], b["valid"][:, t])
        match = pick(ok) & (pick(overlap) > 0) & (pick(slack) < 0) & (j > 0)
        strict.append(match)
        vec = x[..., :2].gather(1, idx[..., None].expand(-1, -1, 2)) - x[..., :2]
        off = (vec[..., 0] * x[..., 2].sin() - vec[..., 1] * x[..., 2].cos()).abs()
        centered.append(match & (off <= 1.0))
        recovered.append(match & (w.argmax(-1) == idx))
        loaded.append(pick(ok) & (pick(overlap) > 0) & (pick(slack) < -1))
    g = {
        k: masks[k]
        for k in ("confirmed_empty", "clean_start", "observed5", "persist_risk5")
    }
    avail = g["persist_risk5"].clone()
    for k in range(1, 6):
        avail &= at(q["series"][:, 10:31], k) == 0
    g["stays_empty5"] = avail
    vals = {}
    for label, seq in zip(
        ("overlap", "centered", "recover", "strict_gap"),
        (strict, centered, recovered, loaded),
    ):
        z = torch.stack(seq, 1)
        vals[label] = at(z, 0).float()
        vals[label + "_full"] = (
            torch.stack([at(z, k) for k in range(-3, 6)]).all(0).float()
        )
    tab = rows(b, g, vals, "audit")
    tab.loc[~tab.group.str.endswith("5"), [k for k in vals if k.endswith("_full")]] = (
        float("nan")
    )
    return tab


def es(x, y):
    def n(v):
        return v[..., :2].square().sum(-1).mean(-2).sqrt()

    S = len(x)
    return n(x - y).mean(0) - sum(
        n(x[i] - x[j]) for i in range(S) for j in range(i)
    ) / (S * (S - 1))


def score(b, g, x, name, layer):
    y = b["x"][:, 11:31]
    S = len(x)
    valid = g["all"]
    v = {
        "path": es(x, y),
        "jerk": 10 * (x[:, :, 1:, :, 4] - x[:, :, :-1, :, 4]).abs().mean((0, 2)),
    }
    if layer is not None:
        z = torch.stack(layer.trace, 1).unflatten(0, (S, len(y)))
        for i, k in enumerate(["strength", "uses_old", "rho", "slow", "fast"]):
            v[k] = (
                z[..., i].mean((0, 2)) if k != "rho" else z[:, :, 5:, :, i].mean((0, 2))
            )
    # Survival of pressure on the original tracked pair until its first release.
    live = (
        footprint(torch.cat([x, y[None]]), b["size"], b["initial26"])[0]
        .float()
        .cumprod(2)
    )
    p = live[:-1].mean(0)
    v["duration_ibs"] = ((p - live[-1]).square() - p * (1 - p) / (S - 1)).mean(1)
    v["duration_abs"] = 0.1 * (p - live[-1]).sum(1).abs()
    # Near includes zero clearance shortfall at exactly two metres.
    marg = margins(y, torch.cat([x, y[None]]), b["size"], valid)
    costs = (2 - marg).relu()
    near = (marg <= 2).float()
    prob = near[:-1].mean(0)
    truth = near[-1]
    r = costs[:-1]
    c = costs[-1]
    cost = (r.mean(0) - c).abs()
    crps = (r - c).abs().mean(0) - sum(
        (r[i] - r[j]).abs() for i in range(S) for j in range(i)
    ) / (S * (S - 1))
    scene = {
        "cost": cost,
        "crps": crps,
        "near_brier": (prob - truth).square() - prob * (1 - prob) / (S - 1),
        "positive": truth,
        "near_prob": prob,
        "alert_error": ((prob >= 0.5) != truth.bool()).float(),
    }
    for k, a in scene.items():
        v[k] = a[:, None].expand_as(valid)
    df = rows(b, g, v, name)
    df.loc[df.group != "risk", list(scene)] = float("nan")
    df.loc[df.group != "dur", ["duration_abs", "duration_ibs"]] = float("nan")
    return df


@torch.no_grad()
def factorial(net, b, noise, name, S):
    """Sensitivity only. Both candidates use a common prefix, draw bank and geometry."""
    d = prefix(b)
    for k in ("rnd27", "eps27"):
        if k in b:
            d[k] = b[k]
    v = d["valid"][:, 10].clone()
    v[:, 0] = False
    B = len(v) // S
    # Cap requested perturbation by the original bounded integrator.
    arms = []
    for sign in (-1, 1):
        a = d["x"].new_zeros(len(v), 20, 2)
        a[:, :5, 0] = sign
        a[:, :, 1] = d["x"][:, 10, 0, 5, None]
        arms.append(rollout(net, d, 10, 20, noise=noise, ego_actions=a)["x"])
    vals = []
    for e in (0, 1):
        for world in (0, 1):
            r = (2 - margins(arms[e], arms[world][None], d["size"], v)[0]).relu()
            vals.append(r.unflatten(0, (S, B)))
    aa, ab, ba, bb = vals
    direct = 0.5 * ((ba - aa) + (bb - ab))
    reaction = 0.5 * ((ab - aa) + (bb - ba))
    total = bb - aa
    torch.testing.assert_close(total, direct + reaction, rtol=1e-5, atol=2e-6)
    df = pd.DataFrame({"key": [key(k) for k in d["sid"][:B]], "model": name})
    for label, val in zip(
        ("aa", "ab", "ba", "bb", "direct", "reaction", "total"),
        [*vals, direct, reaction, total],
    ):
        df[label] = val.mean(0).cpu().numpy()
    df["paired_se"] = (reaction.std(0) / (S**0.5)).cpu().numpy()
    df["reversal"] = (
        (df.direct * df.total < 0) & (df.direct.abs() > 1e-4) & (df.total.abs() > 1e-4)
    ).astype(int)
    df["abs_reaction"] = df.reaction.abs()
    return df


@torch.no_grad()
def evaluate(net, loader, arm, omit, phase, smoke=False):
    net.eval()
    h = net.head27
    h.record = False
    h.test = "normal"
    layer = getattr(h, "response", None)
    dev = next(net.parameters()).device
    rng = torch.Generator(device=dev).manual_seed(17)
    marks = torch.Generator(device=dev).manual_seed(2601)
    tabs = []
    actions = []
    for raw in loader:
        b, q = batch(net, raw)
        if arm == "audit":
            tabs.append(audit_clock(b, q))
        else:
            g = panels(b, q, net.mode)
            S = 8
            d, eps = draw(b, S, rng, marks)
            modes = MODES if arm == "carry" and phase == "val" else ("normal",)
            for k in modes:
                if layer is not None:
                    layer.mode = k
                x = rollout(net, d, 10, 20, noise=eps)["x"].unflatten(
                    0, (S, len(b["x"]))
                )
                tabs.append(
                    score(b, g, x, arm if k == "normal" else arm + "_" + k, layer)
                )
            if layer is not None:
                layer.mode = "normal"
            if arm in ("latent", "carry", "map", "spatial", "risk") and phase == "val":
                actions.append(factorial(net, d, eps, arm, S))
        if smoke:
            break

    def combine(z, cols):
        if not z:
            return None
        df = pd.concat(z, ignore_index=True)
        df = df[~df.key.isin(omit)]
        if df.duplicated(cols).any():
            raise ValueError("duplicate keys")
        return df

    return combine(tabs, ["model", "group", "key"]), combine(actions, ["model", "key"])
