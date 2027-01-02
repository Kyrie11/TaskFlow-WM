"""Exploratory out-of-fold validation. A scene and all its actors stay together."""

import numpy as np
import pandas as pd
import torch

from taskflow.model import rollout
from taskflow.v14 import initial
from tf22.risk import key
from tf29.train import batch
from tf30.report import interval
from tf30.targets import joint_label

from .probe import prefix, project, role


@torch.no_grad()
def features(b, latent, hybrid):
    if b["x"].shape[1] != 11:
        raise ValueError("only an observed prefix is allowed")
    x = initial(b, 10, latent.mode)
    mask = b["valid"][:, 10].clone()
    mask[:, 0] = False

    def mean(z):
        return (z.float() * mask).sum(1) / mask.sum(1).clamp_min(1)

    def run(net):
        y = rollout(net, b, 10, 5, ego_actions=x.new_zeros(len(x), 5, 2))["x"][:, -1]
        return y

    a, h = run(latent), run(hybrid)
    delta = (a[..., :2] - h[..., :2]).norm(dim=-1)
    ref = b["initial26"]
    cv = project(x, False)
    end = role(cv, b)
    _, load, _ = joint_label(x, b["size"], ref, ref)
    _, old, new = joint_label(cv, b["size"], ref, end)
    known = (ref >= 0) & (end >= 0)
    return {
        "m_count": mask.sum(1),
        "m_speed": mean(x[..., 3]),
        "m_accel": mean(x[..., 4].abs()),
        "m_ego": x[:, 0, 3],
        "m_stationary": mean(x[..., 3] < 0.5),
        "d_path": mean(delta),
        "d_peak": delta.masked_fill(~mask, 0).amax(1),
        "d_speed": mean((a[..., 3] - h[..., 3]).abs()),
        "r_ref": mean(ref > 0),
        "r_load": mean(load),
        "r_switch": mean(known & (ref != end)),
        "r_release": mean(known & load & ~old),
        "r_bridge": mean(known & (ref != end) & old),
        "r_enter": mean(known & (end != ref) & new),
        "r_unknown": mean(~known),
        "r_demand": mean(delta * load),
    }


def frame(dl, latent, hybrid, omit):
    pieces = []
    for raw in dl:
        b, _ = batch(latent, raw)
        z = features(prefix(b), latent, hybrid)
        part = pd.DataFrame(
            {k: v.cpu().numpy() for k, v in z.items()}, index=[key(s) for s in b["sid"]]
        )
        pieces.append(part)
    a = pd.concat(pieces, verify_integrity=True).drop(index=list(omit)).sort_index()
    return a.rename_axis("key")


def labels(sources):
    out = {}
    for name in ("hybrid", "latent"):
        t = pd.read_csv(sources[name] / "normal.csv.gz", dtype={"key": str}).set_index(
            ["group", "key"]
        )
        out[name] = pd.concat(
            [
                t.loc["all"][["path_energy"]],
                t.loc["riskXY"][["expected_cost_mae", "near_brier"]],
            ],
            axis=1,
        ).sort_index()
    return out["hybrid"] - out["latent"]


def select(x, y):
    # Target always means hybrid minus latent. Never fit to a held-out scene.
    if not x.index.equals(y.index) or not x.index.is_unique:
        raise ValueError("unmatched scenes")
    if not np.isfinite(x.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
        raise ValueError("non-finite inputs")
    folds = np.array([int(k, 16) % 5 for k in x.index])
    out = pd.DataFrame(index=x.index)
    out["fold"] = folds
    for name, tags in (
        ("motion", ("m_",)),
        ("disagreement", ("m_", "d_")),
        ("task", ("m_", "d_", "r_")),
    ):
        cols = [c for c in x if c.startswith(tags)]
        X = x[cols].to_numpy(dtype=float)
        pred = np.empty(len(X))
        for j in range(5):
            valid = folds == j
            train = ~valid
            if train.sum() < 2 or not valid.any():
                raise ValueError("insufficient fold support")
            mu = X[train].mean(0)
            z = np.clip((X - mu) / np.maximum(X[train].std(0), 1.0e-6), -5, 5)
            z -= z[train].mean(0)
            t = y.path_energy.to_numpy()[train]
            gram = z[train].T @ z[train] + 0.25 * len(t) * np.eye(len(cols))
            w = np.linalg.solve(gram, z[train].T @ (t - t.mean()))
            pred[valid] = t.mean() + z[valid] @ w
        choose = pred < 0
        out[name + "_choice"] = choose.astype(float)
        for k in y:
            out[name + "_" + k] = y[k] * choose
    for k in y:
        out["task_minus_disagreement_" + k] = (
            out["task_" + k] - out["disagreement_" + k]
        )
    return out


def paired(tabs):
    for t in tabs:
        pd.testing.assert_series_equal(t.fold, tabs[0].fold)
    data = np.stack([t.drop(columns="fold").to_numpy() for t in tabs])
    lo, hi = interval(data.mean(0))
    return pd.DataFrame(
        [
            [
                name,
                len(tabs[0]),
                *data[:, :, j].mean(1),
                data[:, :, j].mean(),
                lo[j],
                hi[j],
            ]
            for j, name in enumerate(tabs[0].drop(columns="fold"))
        ],
        columns=["metric", "scenes", "s17", "s29", "s43", "mean", "lo", "hi"],
    )
