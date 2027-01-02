"""Locked prefix benchmark and train-only, regularized motion residual probes."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from taskflow.common import setup
from tf21.experiment import data
from tf22.risk import key
from tf29.select import monitor_loader
from tf29.train import batch
from tf30.config import (
    INDEX,
    OUT,
    SEEDS,
    D,
    R,
    code,
    digest,
    dump,
    parent,
    read,
    signature,
)
from tf30.model import Flow30
from tf30.report import interval
from tf30.targets import target

from . import router
from .blend import solve
from .clock import continuity
from .probe import predict, prefix

ROOT = R / "round31"


def assess(raw, latent, net, rng, weights):
    b, q = batch(net, raw)
    predictions, features, diag, flag = predict(latent, net, prefix(b), rng)
    # All access to measurements beyond t=0 occurs below this line.
    ref = b["initial26"]
    _, nxt, mask, old, new = target(b, q, 0, ref)
    mask &= b["valid"][:, 10:31].all(1)
    masks = {
        "state": mask,
        "alert": mask & flag,
        "front": mask & (ref > 0),
        "open": mask & (ref == 0),
        "kept": mask & (ref == nxt),
        "entry": mask & (ref == 0) & (nxt > 0),
        "ab": mask & (ref > 0) & (nxt > 0) & (nxt != ref),
        "lost": mask & (ref > 0) & (nxt == 0),
        "lost_loaded": mask & (ref > 0) & (nxt == 0) & old,
    }
    diag.update(
        old_label=old.float(),
        new_label=new.float(),
        change=(ref != nxt).float(),
        old_error=(diag["old_prob"] - old.float()).square(),
        new_error=(diag["new_prob"] - new.float()).square(),
    )
    design = torch.stack(
        [predictions[k] for k in ("keep", "cv", "ca", "pointer", "paths")], -1
    )
    if weights is not None:
        for k in ("geomix", "blend"):
            predictions[k] = design @ weights[k]
    for name, p in predictions.items():
        # Raw score of the finite predictive distribution, no MC bias correction.
        good = p.gather(-1, nxt.clamp_min(0)[..., None]).squeeze(-1)
        diag[name + "_brier"] = 1 + p.square().sum(-1) - 2 * good
        diag[name + "_top"] = (p.argmax(-1) == nxt).float()
    vel = b["x"][:, [20, 30], :, 3].transpose(1, 2) - b["x"][:, 10, :, 3:4]
    errors = (
        design
        - torch.nn.functional.one_hot(nxt.clamp_min(0), design.shape[-2])[..., None]
    )
    if weights is not None:
        cm, cv = continuity(b, q)
        masks.update(cm)
        diag.update(cv)
    return features, vel, masks, diag, [key(k) for k in b["sid"]], errors


def fit(batches):
    # One pass. Exactly one weight per scene regardless of number of actors.
    grams = {}
    seen = set()
    cov = 0
    for feats, y, m, _, keys, errors in batches:
        if seen.intersection(keys) or len(set(keys)) != len(keys):
            raise ValueError("duplicate train key")
        seen.update(keys)
        w = m["state"]
        a = (w.double() / w.sum(1, keepdim=True).clamp_min(1)).sqrt()[w][:, None]
        e = (errors[w].double() * a[..., None]).reshape(-1, 5)
        cov = cov + e.T @ e
        for k, x in feats.items():
            f = torch.cat((torch.ones_like(a), x[w].double(), y[w].double()), 1) * a
            grams[k] = grams.get(k, 0) + f.T @ f
    weights = {}
    for k, g in grams.items():
        if g[0, 0] <= 0:
            raise ValueError("no train support")
        g = g / g[0, 0]
        # Standardized ridge with an unpenalized intercept. Fixed regularization.
        v = (g.diag() - g[0].square()).clamp_min(1.0e-6)[:-2]
        v[0] = 0
        weights[k] = torch.linalg.solve(
            g[:-2, :-2] + 1.0e-3 * v.diag(), g[:-2, -2:]
        ).float()
        if not torch.isfinite(weights[k]).all():
            raise ValueError("non-finite fit")
    weights.update(geomix=solve(cov, 3), blend=solve(cov, 5))
    return weights, seen


def score(batches, weights, train, omit):
    rows = []
    seen = set()
    for feats, y, m, vals, keys, _ in batches:
        if (train | seen).intersection(keys) or len(set(keys)) != len(keys):
            raise ValueError("overlap")
        seen.update(keys)
        for name, x in feats.items():
            diff = (weights[name][0] + x @ weights[name][1:] - y).abs()
            vals[name + "_1s"] = diff[..., 0]
            vals[name + "_2s"] = diff[..., 1]
        a = torch.stack(list(m.values()), 1).double()
        n = a.sum(-1)
        v = (a @ torch.stack(list(vals.values()), -1).double()) / n[
            ..., None
        ].clamp_min(1)
        if not torch.isfinite(v).all():
            raise ValueError("non-finite scores")
        arr = torch.cat((n[..., None], v), -1).cpu().numpy()
        for sid, scene in zip(keys, arr):
            if sid in omit:
                continue
            for g, r in zip(m, scene):
                if r[0] > 0:
                    rows.append([sid, g, *r])
    if not omit.issubset(seen):
        raise ValueError("bad holdout")
    table = pd.DataFrame(rows, columns=["key", "group", "actors", *vals])
    clock = table.group.isin(
        (
            "confirmed_empty",
            "clean_start",
            "replacement",
            "observed3",
            "observed5",
            "persist_risk3",
            "persist_risk5",
        )
    )
    for col in vals:
        if col.startswith(("continuous_", "at_confirmation", "old_before")):
            invalid = ~clock
            if col.startswith("continuous_plus"):
                invalid = invalid | ~table.group.str.endswith(col[-1])
            table.loc[invalid, col] = np.nan
        else:
            table.loc[clock, col] = np.nan
    return table, seen - omit


def sources(seed):
    roots = {a: OUT / "val" / f"{a}_{seed}" for a in ("latent", "joint", "hybrid")}
    return roots


def stamp(seed):
    return {
        "version": code(31),
        "seed": seed,
        "batch": int(os.getenv("PROBE_BATCH", "12")),
        "sources": {
            k: [
                signature(k, seed, "val"),
                digest(p / "head.pt"),
                digest(p / "done.json"),
            ]
            for k, p in sources(seed).items()
        },
    }


def done(seed):
    d = ROOT / str(seed)
    try:
        meta = read(d / "done.json")
        return meta["stamp"] == stamp(seed) and all(
            digest(d / k) == meta["files"][k]
            for k in ["scores.csv.gz", "weights.npz", "selector.csv.gz"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


@torch.no_grad()
def run(seed, device="cuda", synthetic=False):
    if seed not in SEEDS:
        raise ValueError(seed)
    setup(seed, device)
    cfg = read(parent(seed, "offset") / "config.json")
    a = SimpleNamespace(**cfg)
    a.data = str(D)
    a.index = str(INDEX)
    a.workers = int(os.getenv("WORKERS", "1"))
    a.eval_batch = a.batch = int(os.getenv("PROBE_BATCH", "12"))
    train = data(a, "train", True)
    val = data(a, "val")
    if a.train_ids_sha != cfg["train_ids_sha"]:
        raise RuntimeError("training split changed")
    _, omit = monitor_loader(val, False)
    if synthetic:
        omit = set()
    nets = []
    for arm, path in sources(seed).items():
        if not synthetic:
            record = read(path / "done.json")
            if (
                record["smoke"]
                or record["signature"] != signature(arm, seed, "val")
                or record["files"]["head.pt"] != digest(path / "head.pt")
                or set(record["monitor_keys"]) != omit
                or len(omit) != 92
            ):
                raise RuntimeError(f"source mismatch {path}")
        net = Flow30(arm, a.hidden).to(device).eval()
        net.load_state_dict(
            torch.load(path / "head.pt", map_location="cpu", weights_only=True)
        )
        net.head27.record = False
        net.head27.test = "normal"
        nets.append(net)

    def stream(dl, s, weights=None):
        rng = torch.Generator(device=device).manual_seed(s)
        for raw in dl:
            yield assess(raw, *nets[:2], rng, weights)

    weights, seen = fit(stream(train, 617))
    result, keys = score(stream(val, 653, weights), weights, seen, omit)
    print(
        "panels",
        len(seen),
        len(keys),
        "actors",
        result.groupby("group").actors.sum().to_dict(),
        flush=True,
    )
    xf = router.frame(val, nets[0], nets[2], omit)
    if synthetic:
        return result
    sel = router.select(xf, router.labels(sources(seed)))
    if (len(seen), len(keys)) != (3952, 367):
        raise ValueError("panel sizes")
    rel = result[result.group == "state"]
    want = pd.read_csv(
        sources(seed)["joint"] / "normal.csv.gz", usecols=["key", "actors", "group"]
    )
    if dict(zip(rel.key, rel.actors)) != {
        r.key: r.actors for r in want.itertuples() if r.group == "state5"
    }:
        raise ValueError("reference panel disagreement")
    d = ROOT / str(seed)
    d.mkdir(exist_ok=True, parents=True)
    result.to_csv(d / "scores.csv.gz", index=False)
    sel.to_csv(d / "selector.csv.gz")
    np.savez(d / "weights.npz", **{k: v.cpu().numpy() for k, v in weights.items()})
    dump(
        d / "done.json",
        {
            "stamp": stamp(seed),
            "mix": {k: weights[k].cpu().tolist() for k in ("geomix", "blend")},
            "train": len(seen),
            "validation": len(keys),
            "files": {
                k: digest(d / k)
                for k in ("weights.npz", "scores.csv.gz", "selector.csv.gz")
            },
        },
    )


def summary(tabs):
    index = ["group", "key"]
    tabs = [t.set_index(index).sort_index() for t in tabs]
    for t in tabs:
        pd.testing.assert_series_equal(t.actors, tabs[0].actors)
    out = []
    for name, a in tabs[0].groupby(level=0):
        vals = []
        for t in tabs:
            z = t.loc[a.index].copy()
            for p, q in [
                ("cv", "keep"),
                ("ca", "cv"),
                ("paths", "cv"),
                ("paths", "pointer"),
                ("blend", "geomix"),
                ("blend", "paths"),
            ]:
                for h in ["_top", "_brier"]:
                    z[p + "-" + q + h] = z[p + h] - z[q + h]
            for p, q in [
                ("split_joint", "blind"),
                ("split_joint", "split_prod"),
                ("split_joint", "union_joint"),
                ("union_joint", "union_prod"),
                ("split_joint", "base"),
            ]:
                for h in ["_1s", "_2s"]:
                    z[p + "-" + q + h] = z[p + h] - z[q + h]
            z = z.dropna(axis=1, how="all")
            if not np.isfinite(z.to_numpy()).all():
                raise RuntimeError("partial score column")
            vals.append(z.to_numpy())
        v = np.stack(vals)
        mu = v.mean(0)
        lo, hi = interval(mu)
        for k, m in enumerate(z.columns):
            out.append(
                [
                    name,
                    m,
                    len(a),
                    a.actors.sum(),
                    *v[:, :, k].mean(1),
                    mu[:, k].mean(),
                    lo[k],
                    hi[k],
                ]
            )
    return pd.DataFrame(
        out,
        columns=[
            "group",
            "metric",
            "scenes",
            "actors",
            "s17",
            "s29",
            "s43",
            "mean",
            "lo",
            "hi",
        ],
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
