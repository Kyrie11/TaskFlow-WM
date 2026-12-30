"""Independent CPU audits. No training data, raw motion or scenario identifiers are exported."""

import sys, os, fcntl, random, time, json
import numpy as np, pandas as pd
from .config import *
from tf20.report import boot


def ci(a):
    v = np.asarray(a, float)
    if not len(v):
        return [0, np.nan, np.nan, np.nan]
    return [len(v), v.mean(), *boot(v)]


def evaluate(train, val, sp):
    """One-dimensional log projection. Both endpoints need empirical and physical coverage."""
    from tf22.support import fit

    X = train[:, 7:]
    V = val[:, 7:]
    Y = train[:, 4:7]
    r = np.zeros_like(Y)
    for i in range(5):
        m = train[:, 0] == i
        assert m.any()
        r[m] = Y[m] - X[m] @ fit(X[~m], Y[~m])
    res = val[:, 4:7] - V @ fit(X, Y)
    scale = np.maximum(X.std(0), 0.1)
    # Local neighborhoods, same context coordinates and no future actor motion in support.
    rows = []
    for tight in [0, 1]:
        sel = train[:, 2] == tight
        ids = np.flatnonzero(val[:, 2] == tight)
        if sel.sum() < 64 or not len(ids):
            rows.append(dict(tight=tight, ntrain=sel.sum(), total=len(ids), status="insufficient"))
            continue

        def basis(z):
            return np.stack([np.ones(len(z)), z[:, 7].clip(0, 2), z[:, 6].clip(-2, 2)], 1)

        stats = []
        for i in ids:
            dist = np.linalg.norm((X[sel] - V[i]) / scale, axis=1)
            j = np.argpartition(dist, 63)[:64]
            lo, hi = np.quantile(train[sel, 4][j], [0.05, 0.95])
            ae = V[i, 4] * 5
            lo = max(lo, ae - 1, -6)
            hi = min(hi, ae + 1, 4)
            a = val[i, 4]
            stats.append(
                [a - 0.1 >= lo and a + 0.1 <= hi and np.var(r[sel, 0][j]) >= 0.01, dist[j].max()]
            )
        ok, radius = np.asarray(stats).T
        for cap in [3.0, 6.0]:
            keep = ids[(ok > 0) & (radius <= cap)]
            for n in [1, 3]:
                for k, tag in [(1, "same_tick"), (2, "next_half_second")]:
                    design = r[sel, :1] * basis(X[sel])[:, :n]
                    beta = fit(design, r[sel, k])
                    slope = basis(V[keep])[:, :n] @ beta
                    e = res[keep, k]
                    gain = (e - res[keep, 0] * slope) ** 2 - e**2
                    z = pd.Series(gain, index=val[keep, 1]).groupby(level=0).mean()
                    number, mean, lo, hi = ci(z)
                    rows.append(
                        dict(
                            tight=tight,
                            radius=cap,
                            features=n,
                            target=tag,
                            ntrain=sel.sum(),
                            total=len(ids),
                            supported=len(keep),
                            scenes=number,
                            delta_mse=mean,
                            lo=lo,
                            hi=hi,
                            slope=slope.mean() if number else None,
                            clipped=val[keep, 3].mean() if number else None,
                            status="diagnostic" if number else "unsupported",
                        )
                    )
    return pd.DataFrame(rows).assign(split=sp)


def run():
    from tf22.support import collect

    tr = collect("train")
    OUT.mkdir(exist_ok=True, parents=True)
    tables = [evaluate(tr, collect(sp), sp) for sp in SPLITS]
    temp = OUT / "support.tmp"
    pd.concat(tables).to_csv(temp, index=False)
    temp.replace(OUT / "support.csv")


if __name__ == "__main__":
    run()
