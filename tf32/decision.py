"""Evaluate a common supported action set against independent reference costs.
No costs are inferred for absent actions. Lower is better. Designed for offline studies.
"""

import argparse

import numpy as np
import pandas as pd


def score(data, columns):
    keys = ["episode", "tick", "action"]
    required = keys + ["supported", "reference", *columns]
    if (
        not columns
        or len(set(columns)) != len(columns)
        or set(columns) & set(required[:5])
    ):
        raise ValueError("use distinct model prediction columns")
    if data.empty or data.duplicated(keys).any() or data[keys].isna().any().any():
        raise ValueError("non-unique or incomplete action key")
    if not data.supported.isin([0, 1]).all():
        raise ValueError("supported must be binary")
    active = data.loc[data.supported == 1, required].copy()
    if (
        active.empty
        or not np.isfinite(active[["reference", *columns]].to_numpy(float)).all()
    ):
        raise ValueError(
            "independent references and all predictions required on shared support"
        )
    if len(active.groupby(keys[:2])) != len(data.groupby(keys[:2])):
        raise ValueError("empty support")
    rows = []
    for (ep, t), z in active.groupby(keys[:2], sort=True):
        if len(z) < 2:
            raise ValueError("at least two supported actions per decision")
        z = z.sort_values("action").reset_index(drop=True)
        best = z.reference.min()
        for name in columns:
            costs = z[name].to_numpy(float)
            j = int(costs.argmin())
            margin = np.sort(costs)[1] - costs[j]
            r = z.reference.iloc[j] - best
            rows.append(
                {
                    "episode": ep,
                    "tick": t,
                    "model": name,
                    "choice": z.action.iloc[j],
                    "regret": r,
                    "margin": margin,
                    "optimal": float(r == 0),
                    "candidates": len(z),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    output = score(
        pd.read_csv(args.csv, dtype={"episode": str, "action": str}), args.models
    )
    output.to_csv(args.out, index=False)
    print(
        output.groupby(["model", "episode"])[["regret", "optimal"]]
        .mean()
        .groupby("model")
        .mean()
    )
