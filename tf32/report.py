"""Report complete three-seed pairs only, with scene as resampling unit."""

import numpy as np
import pandas as pd

from tf30.config import SEEDS
from tf30.report import interval

from .model import ARMS

PAIRS = [(a, "latent") for a in ARMS] + [
    ("dense", "plain"),
    ("soft", "dense"),
    ("soft", "fixed"),
    ("soft", "cv"),
    ("soft", "soft:cv"),
    ("soft", "scalar"),
    ("soft", "soft:instant"),
    ("soft", "soft:blind"),
    ("soft", "soft:product"),
    ("soft", "soft:fixed"),
    ("soft", "blind"),
    ("soft", "instant"),
    ("soft", "product"),
    ("switch", "soft"),
    ("both", "latent"),
    ("both", "none"),
    ("local", "none"),
    ("refresh", "none"),
    ("role", "none"),
    ("anchor", "none"),
    ("refresh", "role"),
    ("refresh", "anchor"),
    ("both", "local"),
    ("both", "refresh"),
    ("center", "both"),
    ("keepXi", "both"),
    ("keepGRU", "both"),
    ("noExec", "both"),
]
REPLAY = {
    "none",
    "local",
    "refresh",
    "both",
    "role",
    "anchor",
    "keepXi",
    "keepGRU",
    "center",
    "noExec",
}
M = [
    "path",
    "late",
    "jerk",
    "speed_sd",
    "cost",
    "near_brier",
    "ptr_brier",
    "ptr_top1",
    "phase_brier",
    "invalid",
]


PARTITION = ("OO", "AA", "entry", "ab", "lost", "other")


def path_parts(tables, arms, phase, left, right):
    """Match the paper's all-scene denominator, including zero-mass groups."""
    z = tables[0]
    total = z.xs("all").actors
    mass = (
        z.actors.unstack("group")
        .reindex(index=total.index, columns=PARTITION)
        .fillna(0)
    )
    np.testing.assert_array_equal(mass.sum(axis=1).to_numpy(), total.to_numpy())
    weights = mass.div(total, axis=0)
    a = np.stack([x.path.to_numpy() for x in tables]).reshape(len(arms), len(SEEDS), -1)
    delta = a[0] - a[1]
    if len(arms) == 4:
        delta = delta - a[2] + a[3]
    values = []
    for row in delta:
        scores = (
            pd.Series(row, index=z.index).unstack("group").reindex(index=total.index)
        )
        parts = scores.reindex(columns=PARTITION).fillna(0) * weights
        np.testing.assert_allclose(
            parts.sum(axis=1), scores["all"], rtol=1e-6, atol=1e-7
        )
        values.append(parts.to_numpy())
    values = np.stack(values)
    lo, hi = interval(values.mean(0))
    for j, group in enumerate(PARTITION):
        seeds = values[:, :, j].mean(1)
        yield [
            phase,
            left,
            right,
            group,
            len(total),
            weights[group].mean(),
            *seeds,
            seeds.mean(),
            lo[j],
            hi[j],
        ]


def summarize(frames):
    levels = []
    comparisons = []
    identity = []
    gates = []
    clock = []
    contributions = []
    for phase in sorted({k[0] for k in frames}):
        tables = {}
        for (p, arm, s), f in frames.items():
            if phase != p:
                continue
            if arm == "clock":
                for name, block in f.groupby("group"):
                    v = block.drop(columns=["key", "actors", "group", "model"]).dropna(
                        axis=1, how="all"
                    )
                    for k in v:
                        n = block.actors
                        clock.append(
                            [
                                phase,
                                name,
                                k,
                                len(v),
                                int(n.sum()),
                                round(float((n * v[k]).sum())),
                                v[k].mean(),
                                np.average(v[k], weights=n),
                            ]
                        )
                continue
            for model, d in f.groupby("model"):
                tables[model, s] = (
                    d.set_index(["group", "key"]).sort_index().drop(columns="model")
                )
        valid = {
            model for model, _ in tables if all((model, s) in tables for s in SEEDS)
        }
        for model in sorted(valid):
            t = [tables[model, s] for s in SEEDS]
            for x in t:
                pd.testing.assert_series_equal(t[0].actors, x.actors)
            for name, d in t[0].groupby(level=0):
                vals = pd.concat([x.loc[d.index].mean() for x in t], axis=1).mean(
                    axis=1
                )
                if "vs_cv" in d and d["vs_cv"].notna().all():
                    for k in ("vs_cv", "vs_keep"):
                        diff = np.stack([x.loc[d.index, k].to_numpy() for x in t])
                        lo, hi = interval(diff.mean(0)[:, None])
                        identity.append(
                            [
                                phase,
                                model,
                                name,
                                k,
                                len(d),
                                *diff.mean(1),
                                diff.mean(),
                                lo[0],
                                hi[0],
                            ]
                        )
                levels.append(
                    dict(
                        phase=phase,
                        model=model,
                        group=name,
                        n=len(d),
                        count=int(d.actors.sum()),
                        **vals.drop("actors").dropna().to_dict(),
                    )
                )
        for left, right in PAIRS + [("interaction", "factorial")]:
            arms = (
                (left, right)
                if left != "interaction"
                else ("both", "local", "refresh", "none")
            )
            if not set(arms) <= valid:
                continue
            t = [tables[a, s] for a in arms for s in SEEDS]
            for x in t:
                pd.testing.assert_series_equal(t[0].actors, x.actors)
            if set(arms) & REPLAY or left in ("soft", "switch"):
                contributions.extend(path_parts(t, arms, phase, left, right))
            use = {}
            for name, d in t[0].groupby(level=0):
                if name not in (
                    "all",
                    "risk",
                    "state",
                    "OO",
                    "AA",
                    "empty",
                    "loaded",
                    "alert",
                    "entry",
                    "ab",
                    "lost",
                    "tight",
                    "other",
                ):
                    continue
                fields = [
                    k for k in M if all(k in x for x in t) and np.isfinite(d[k]).all()
                ]
                if name == "risk":
                    fields = ["cost", "near_brier"]
                if name not in ("all", "risk", "state"):
                    fields = [
                        k
                        for k in fields
                        if k
                        in (
                            "path",
                            "ptr_top1",
                            "ptr_brier",
                            "late",
                            "speed_sd",
                            "jerk",
                            "invalid",
                        )
                    ]
                if not fields:
                    continue
                arr = np.stack(
                    [x.loc[d.index, fields].to_numpy(dtype=float) for x in t]
                ).reshape(len(arms), 3, len(d), -1)
                if not np.isfinite(arr).all():
                    raise ValueError("mixed masks")
                dv = arr[0] - arr[1]
                if len(arms) == 4:
                    dv = dv - arr[2] + arr[3]
                lo, hi = interval(dv.mean(0))
                for j, k in enumerate(fields):
                    delta = dv[:, :, j].mean(1)
                    v = delta.mean()
                    comparisons.append(
                        [
                            phase,
                            left,
                            right,
                            name,
                            k,
                            len(d),
                            *delta,
                            v,
                            lo[j],
                            hi[j],
                            arr[1, :, :, j].mean() if len(arms) == 2 else np.nan,
                        ]
                    )
                    use[name, k] = (
                        v,
                        hi[j],
                        int((delta < 0).sum()),
                        arr[1, :, :, j].mean(),
                    )
            if len(arms) == 2 and ("risk", "cost") in use and ("all", "path") in use:
                a, b, c, e = use["all", "path"]
                v, hi, n, r = use["risk", "cost"]
                guard = use["risk", "near_brier"][1] <= 0.001 and b <= 0.005 * e
                gates.append(
                    [
                        phase,
                        left,
                        right,
                        guard,
                        a <= -0.005 * e and b < 0 and c >= 2,
                        v <= -0.02 * r and hi < 0 and n >= 2,
                    ]
                )
    return {
        "levels": pd.DataFrame(levels),
        "path_contributions": pd.DataFrame(
            contributions,
            columns=[
                "phase",
                "left",
                "right",
                "group",
                "all_scenes",
                "weight",
                "s17",
                "s29",
                "s43",
                "mean",
                "lo",
                "hi",
            ],
        ),
        "identity": pd.DataFrame(
            identity,
            columns=[
                "phase",
                "model",
                "group",
                "comparison",
                "n",
                "s17",
                "s29",
                "s43",
                "mean",
                "lo",
                "hi",
            ],
        ),
        "paired": pd.DataFrame(
            comparisons,
            columns=[
                "phase",
                "left",
                "right",
                "group",
                "metric",
                "n",
                "s17",
                "s29",
                "s43",
                "mean",
                "lo",
                "hi",
                "ref",
            ],
        ),
        "gates": pd.DataFrame(
            gates, columns=["phase", "left", "right", "guard", "path_win", "cost_win"]
        ),
        "continuity": pd.DataFrame(
            clock,
            columns=[
                "phase",
                "group",
                "metric",
                "scenes",
                "actors",
                "positives",
                "scene_rate",
                "actor_rate",
            ],
        ),
    }
