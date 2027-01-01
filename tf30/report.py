"""Scene paired comparisons. Strict panels, deterministic scene bootstrap."""

import numpy as np
import pandas as pd
from .config import ADAPT, ARMS, SEEDS, SPLITS, trials

PAIR = [
    "hybrid latent",
    "unpriced hybrid",
    "unpriced latent",
    "joint factor",
    "joint free",
    "factor free",
    "memory joint",
    "memory forget",
    "sample joint",
]
PAIR += [a + " latent" for a in ADAPT]
STATE = "state5 handoff5 entry5 lost5 pressure5 prefix_open prefix_front dual5".split()
GROUPS = {
    "all": "branch_abs probe_head probe_load probe_coverage probe_disagreement path_energy ade jerk onset_ibs_mc_corrected aba multiple follow gap corridor carry_used",
    "riskXY": "expected_cost_mae near_brier miss2 false2",
    "risk19": "head_ibs mc_ibs mc_brier head_exit head_new timing_gain",
    "ego_risk": "head_ibs mc_ibs head_exit head_new timing_gain",
    "physical": "phys_ibs phys_brier path_energy",
    "tight20": "branch_abs probe_head probe_load probe_coverage probe_disagreement path_energy aba multiple follow gap corridor",
    "aligned_open": "path_energy phys_ibs",
    "exit_open": "path_energy",
    "exit_new": "path_energy",
    "all_open_exits": "path_energy phys_ibs",
    **{
        g: "path_energy joint_mc id_mc id_top1 joint_head dep_gain joint_gap ptr_top1 ptr_top3 ptr_brier"
        for g in STATE
    },
}


def interval(v):
    # Avoid resampling a large 3D tensor for every metric.
    n = len(v)
    rng = np.random.default_rng(2601)
    boot = []
    for i in range(20):
        k = rng.integers(n, size=(100, n))
        w = np.bincount((k + np.arange(100)[:, None] * n).ravel(), minlength=100 * n).reshape(
            100, n
        )
        boot.append(w @ v / n)
    return np.quantile(np.concatenate(boot), [0.025, 0.975], axis=0)


def summarize(dirs, folder):
    stats = []
    sums = []
    single = []
    for phase in SPLITS:
        tab = {}
        pairs = PAIR.copy()
        for a in ARMS:
            for test in trials(a, phase):
                name = a if test == "normal" else a + ":" + test
                if test != "normal":
                    pairs.append(name + " " + a)
                cells = []
                for seed in SEEDS:
                    d = dirs.get((phase, a, seed))
                    if not d:
                        continue
                    frame = pd.read_csv(d / (test + ".csv.gz"), dtype={"key": str})
                    assert not frame.duplicated(["group", "key"]).any()
                    group = frame.groupby("group")
                    sums.append(
                        group.mean(numeric_only=True)
                        .assign(
                            actors=group.actors.sum(),
                            scenes=group.size(),
                            arm=name,
                            phase=phase,
                            seed=seed,
                        )
                        .reset_index()
                    )
                    cells.append(frame.set_index(["group", "key"]).sort_index())
                if len(cells) != 3:
                    continue
                if not all(c.actors.equals(cells[0].actors) for c in cells):
                    raise ValueError("seed mismatch " + name)
                tab[name] = cells
                for g, m in [
                    ("risk19", "timing_gain"),
                    ("ego_risk", "timing_gain"),
                    ("state5", "dep_gain"),
                    ("handoff5", "dep_gain"),
                    ("lost5", "dep_gain"),
                ]:
                    if m not in cells[0] or g not in cells[0].index.get_level_values(0):
                        continue
                    x = np.stack([c.xs(g)[m].values for c in cells], 1)
                    if len(x) < 2:
                        continue
                    assert np.isfinite(x).all()
                    lo, hi = interval(x.mean(1)[:, None])
                    single.append([phase, name, g, m, len(x), *x.mean(0), x.mean(), lo[0], hi[0]])
        for pair in pairs:
            left, right = pair.split()
            if left not in tab or right not in tab:
                continue
            l, r = tab[left], tab[right]
            if not l[0].actors.equals(r[0].actors):
                raise ValueError("panel mismatch " + pair)
            for g, ms in GROUPS.items():
                if g not in l[0].index.get_level_values(0):
                    continue
                fields = [k for k in ms.split() if k in l[0] and k in r[0]]

                def read(c):
                    return np.stack([d.xs(g)[fields].to_numpy() for d in c], 1)

                x, y = read(l), read(r)
                if len(x) < 2:
                    continue
                z = (x - y).mean(1)
                assert np.isfinite(z).all(), (pair, g)
                lo, hi = interval(z)
                for j, k in enumerate(fields):
                    stats.append(
                        [
                            phase,
                            pair,
                            g,
                            k,
                            len(z),
                            *(x - y)[:, :, j].mean(0),
                            z[:, j].mean(),
                            lo[j],
                            hi[j],
                            np.median(z[:, j]),
                            y[:, :, j].mean(),
                        ]
                    )
    if sums:
        pd.concat(sums).to_csv(folder / "summary.csv.gz", index=False)
    pd.DataFrame(single, columns="phase arm group metric n s17 s29 s43 mean lo hi".split()).to_csv(
        folder / "gains.csv.gz", index=False
    )
    df = pd.DataFrame(
        stats, columns="phase contrast group metric n s17 s29 s43 mean lo hi median ref".split()
    )
    df.to_csv(folder / "paired.csv.gz", index=False)
    gates(df).to_csv(folder / "gates.csv.gz", index=False)


def gates(df):
    # Predeclared screening thresholds, not claims of closed-loop benefit.
    rows = []
    for pair in [
        "joint latent",
        "joint free",
        "joint factor",
        "memory joint",
        "memory forget",
        "sample joint",
        "unpriced hybrid",
    ]:
        for phase in SPLITS:
            d = df[(df.phase == phase) & (df.contrast == pair)].set_index(["group", "metric"])
            try:
                pe = d.loc[("all", "path_energy")]
                es = d.loc[("state5", "joint_mc")]
                cost = d.loc[("riskXY", "expected_cost_mae")]
                br = d.loc[("riskXY", "near_brier")]
                chang = d.loc[("handoff5", "path_energy")]

                def passed(x, b):
                    return (
                        x["mean"] <= -b * x.ref
                        and x.hi < 0
                        and (x[["s17", "s29", "s43"]] < 0).sum() >= 2
                    )

                # Non-inferiority on all-scene path and near-event forecast.
                safe = pe.hi <= 0.005 * pe.ref and br.hi <= 0.001
                rows.append(
                    [
                        pair,
                        phase,
                        pe["mean"],
                        es["mean"],
                        cost["mean"],
                        br["mean"],
                        chang.n,
                        safe,
                        passed(pe, 0.005),
                        passed(es, 0.02),
                        passed(cost, 0.02),
                        chang.n >= 100 and passed(chang, 0.01),
                    ]
                )
            except KeyError:
                continue
    return pd.DataFrame(
        rows,
        columns="contrast phase path_diff joint_diff cost_diff brier_diff n_handoff guard path_win state_win cost_win handoff_win".split(),
    )
