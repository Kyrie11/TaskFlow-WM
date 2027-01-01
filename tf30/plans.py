"""Optional offline comparison on the SAME candidates evaluated by an independent source.
One row per (scene, action). Lower costs are better. No model supplies its own labels.
"""

import argparse
import pandas as pd
import numpy as np


def paired(data):
    cols = "scene action supported reference latent proposed".split()
    if not set(cols) <= set(data):
        raise ValueError("missing columns")
    if data[cols].isna().any().any() or data.duplicated(["scene", "action"]).any():
        raise ValueError("incomplete or duplicate rows")
    if not data.supported.isin([0, 1]).all():
        raise ValueError("supported must be 0/1")
    if not np.isfinite(data[cols[3:]].values).all():
        raise ValueError("nonfinite costs")
    rows = []
    for scene, d in data[data.supported == 1].groupby("scene"):
        if len(d) < 2:
            continue
        d = d.sort_values("action")
        # Apply the same deterministic tie rule to both policies.
        v = d.reference.to_numpy()
        i, j = (d[c].to_numpy().argmin() for c in ["latent", "proposed"])
        rows.append([scene, len(d), v[i] - v.min(), v[j] - v.min(), v[j] - v[i], int(i != j)])
    if not rows:
        raise ValueError("no independently evaluated supported scene with two candidates")
    return pd.DataFrame(
        rows, columns="scene candidates latent_regret proposed_regret difference switched".split()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    raw = pd.read_csv(args.input, dtype={"scene": str, "action": str})
    table = paired(raw)
    table.to_csv(args.output, index=False)
    print("supported scenes", len(table), "of", raw.scene.nunique())
    print(table.mean(numeric_only=True))
    if len(table) > 1:
        from .report import interval

        print("paired scene interval", interval(table.difference.to_numpy()[:, None]).ravel())
