"""Ceiling on empirical improvement from a binary scene-level selector."""

import numpy as np
import pandas as pd

from tf30.report import interval


def ceiling(difference):
    """Difference = alternative loss - reference loss per seed,scene.
    Same two banks of predictions and evaluation draws throughout.
    """
    d = np.asarray(difference, dtype=float)
    if d.ndim != 2 or not d.size or not np.isfinite(d).all():
        raise ValueError("invalid paired losses")
    avg = d.mean()
    absolute = np.abs(d).mean()
    return {
        "delta": avg,
        "abs_delta": absolute,
        "gain_reference_to_oracle": np.maximum(-d, 0).mean(),
        "gain_best_to_oracle": max(0.0, 0.5 * (absolute - abs(avg))),
        "gain_shared_to_oracle": max(0.0, 0.5 * (np.abs(d.mean(0)).mean() - abs(avg))),
    }


def selection(tabs):
    tabs = [t.set_index(["group", "key"]).sort_index() for t in tabs]
    rows = []
    for t in tabs:
        pd.testing.assert_series_equal(t.actors, tabs[0].actors)
    for name, a in tabs[0].groupby(level=0):
        if name not in (
            "state",
            "alert",
            "front",
            "kept",
            "entry",
            "ab",
            "lost",
            "lost_loaded",
            "open",
        ):
            continue
        for lhs, rhs in (
            ("paths_brier", "cv_brier"),
            ("blend_brier", "geomix_brier"),
            ("split_joint_2s", "blind_2s"),
            ("split_joint_2s", "split_prod_2s"),
            ("split_joint_2s", "base_2s"),
        ):
            d = np.stack(
                [(t.loc[a.index, lhs] - t.loc[a.index, rhs]).to_numpy() for t in tabs]
            )
            lo, hi = interval(abs(d).mean(0))
            rows.append(
                {
                    "group": name,
                    "alternative": lhs,
                    "reference": rhs,
                    "n": len(a),
                    **ceiling(d),
                    "abs_lo": lo,
                    "abs_hi": hi,
                }
            )
    return pd.DataFrame(rows)
