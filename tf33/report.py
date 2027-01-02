"""Three-seed, paired scene summaries with distinct factual and hypothetical outcomes."""

import numpy as np
import pandas as pd

from tf30.config import SEEDS
from tf30.report import interval

from .model import ARMS, MODES

PAIRS = (
    [(k, "latent") for k in ARMS]
    + [
        ("ref", "ctx"),
        ("map", "ref"),
        ("carry", "map"),
        ("carry", "ref"),
        ("carry", "spatial"),
        ("carry", "fixed"),
        ("carry", "noRef"),
        ("risk", "carry"),
        ("spatial", "map"),
    ]
    + [("carry", "carry_" + x) for x in MODES[1:]]
)


def compare(u, v, left, right, phase, group, metrics):
    base = u[0]
    for f in u + v:
        pd.testing.assert_index_equal(f.index, base.index)
        if "actors" in f:
            pd.testing.assert_series_equal(f.actors, base.actors)
        if "positive" in f and group == "risk":
            pd.testing.assert_series_equal(f.positive, base.positive)
    data = np.stack([f[metrics].to_numpy() for f in u + v]).astype(float)
    if not np.isfinite(data).all():
        raise ValueError("incompatible risk sets")
    delta = data[:3] - data[3:]
    lo, hi = interval(delta.mean(0))
    for i, k in enumerate(metrics):
        byseed = delta[:, :, i].mean(1)
        yield {
            "phase": phase,
            "group": group,
            "left": left,
            "right": right,
            "metric": k,
            "n": len(base),
            "ref": data[3:, :, i].mean(),
            "s17": byseed[0],
            "s29": byseed[1],
            "s43": byseed[2],
            "mean": byseed.mean(),
            "lo": lo[i],
            "hi": hi[i],
        }


def summarize(frames, actions):
    levels = []
    paired = []
    clock = []
    sensitivity = []
    gates = []
    diff = []
    for ph in sorted({key[0] for key in frames}):
        tables = {}
        for (p, arm, seed), f in frames.items():
            if p != ph:
                continue
            if arm == "audit":
                for g, b in f.groupby("group"):
                    for k in b.drop(columns=["model", "key", "actors", "group"]).dropna(
                        axis=1, how="all"
                    ):
                        if b[k].isna().any():
                            raise ValueError("audit nan")
                        clock.append(
                            {
                                "phase": p,
                                "group": g,
                                "metric": k,
                                "scenes": len(b),
                                "actors": b.actors.sum(),
                                "positive": round((b[k] * b.actors).sum()),
                                "scene_mean": b[k].mean(),
                            }
                        )
                continue
            for (model, group), block in f.groupby(["model", "group"]):
                tables.setdefault((model, group), {})[seed] = (
                    block.drop(columns=["model", "group"]).set_index("key").sort_index()
                )
        full = {
            k: [b[s] for s in SEEDS] for k, b in tables.items() if set(b) == set(SEEDS)
        }
        for (m, g), blocks in full.items():
            for b in blocks:
                pd.testing.assert_series_equal(blocks[0].actors, b.actors)
            vals = pd.concat([b.mean() for b in blocks], axis=1).mean(1).dropna()
            levels.append(
                dict(
                    phase=ph,
                    model=m,
                    group=g,
                    n=len(blocks[0]),
                    actors=blocks[0].actors.sum(),
                    **vals.drop("actors").to_dict(),
                )
            )
        for l, r in PAIRS:
            if (l, "all") not in full or (r, "all") not in full:
                continue
            result = {}
            for g in sorted({k[1] for k in full if k[0] in (l, r)}):
                metrics = {
                    "risk": ["near_brier", "cost", "crps", "alert_error"],
                    "dur": ["path", "duration_ibs", "duration_abs"],
                    "all": ["path", "jerk"],
                }.get(g, ["path"])
                for row in compare(full[l, g], full[r, g], l, r, ph, g, metrics):
                    result[g, row["metric"]] = row
                    paired.append(row)

            def win(x, p):
                return (
                    x["mean"] <= -p * x["ref"]
                    and x["hi"] < 0
                    and sum(x[k] < 0 for k in ("s17", "s29", "s43")) >= 2
                )

            path = result["all", "path"]
            cost = result["risk", "cost"]
            guard = (
                path["hi"] <= 0.005 * path["ref"]
                and result["risk", "near_brier"]["hi"] <= 0.001
            )
            gates.append(
                {
                    "phase": ph,
                    "left": l,
                    "right": r,
                    "guard": guard,
                    "path_win": win(path, 0.005),
                    "cost_win": win(cost, 0.02),
                    "accepted": guard and (win(path, 0.005) or win(cost, 0.02)),
                }
            )
    amps = {}
    for (p, a, s), f in actions.items():
        if p != "val":
            raise ValueError("sensitivity is validation only")
        amps.setdefault(a, {})[s] = (
            f.drop(columns="model").set_index("key").sort_index()
        )
    amps = {a: [v[s] for s in SEEDS] for a, v in amps.items() if set(v) == set(SEEDS)}
    for a, x in amps.items():
        for f in x:
            pd.testing.assert_index_equal(f.index, x[0].index)
            np.testing.assert_allclose(f.direct + f.reaction, f.total, atol=3e-6)
        sensitivity.append(
            dict(
                model=a,
                n=len(x[0]),
                **pd.concat([f.mean() for f in x], axis=1).mean(1).to_dict(),
            )
        )
        if a != "latent" and "latent" in amps:
            diff.extend(
                compare(
                    x,
                    amps["latent"],
                    a,
                    "latent",
                    "val",
                    "hypothetical",
                    ["reaction", "abs_reaction", "reversal"],
                )
            )
    return {
        k: pd.DataFrame(v)
        for k, v in {
            "levels": levels,
            "paired": paired,
            "gates": gates,
            "clock": clock,
            "sensitivity": sensitivity,
            "sensitivity_delta": diff,
        }.items()
        if v
    }
