"""Strict matched panels, scene bootstrap after averaging seeds."""

from .config import *
import pandas as pd, numpy as np

PAIRS = """routes hybrid
bias strong
damp strong
both bias
gain both
speedAnchor gain
freeSpeed both
freeSpeed speedAnchor
context strong
latent context
fresh context
pin fresh
geometry context
value geometry
exec value
event value
hybrid value
hybrid exec
hybrid event
hybrid exec event value
hybrid fresh
hybrid pin
hybrid context
hybrid latent
hybrid strong
hybrid fixed
exec direct
hybrid direct
hybrid noGRU
hybrid memoryless
relative hybrid
long hybrid
discover hybrid
hybrid:arReset hybrid:ar"""
for a, tests in EXTRA.items():
    for t in tests:
        PAIRS += "\n" + a + ":" + t + " " + a
MET = "ade energy speed fde jerk jerk8 onset_ibs_mc_corrected onset_time_mae onset_pred onset_miss_mass onset_false_mass reset multiple exposure acceleration_effect branch_abs branch_dv branch_da branch_switch branch_switch_abs".split()


def summarize(dirs, folder):
    stats = []
    sums = []
    for phase in SPLITS:
        arms = ARMS if phase == "val" else REPLICATE
        tab = {}
        for arm in arms:
            for trial in trials(arm, phase):
                name = arm if trial == "normal" else arm + ":" + trial
                cells = []
                for s in SEEDS:
                    root = dirs.get((phase, arm, s))
                    if root is None:
                        continue
                    t = pd.read_csv(root / (trial + ".csv.gz"), dtype={"key": str})
                    assert not t.duplicated(["key", "group"]).any()
                    q = t.groupby("group")
                    sums.append(
                        q.mean(numeric_only=True)
                        .assign(scenes=q.size(), actors=q.actors.sum(), arm=name, seed=s, phase=phase)
                        .reset_index()
                    )
                    cells.append(t.set_index(["group", "key"]).sort_index())
                if len(cells) != 3:
                    continue
                if not all(t.actors.equals(cells[0].actors) for t in cells):
                    raise ValueError(name + " seed mismatch")
                tab[name] = cells
        for pair in PAIRS.splitlines():
            names = pair.split()
            if not set(names) <= tab.keys():
                continue
            base = tab[names[0]][0]
            if not all(tab[k][0].actors.equals(base.actors) for k in names):
                raise ValueError(pair + " panel mismatch")
            for g in base.index.unique(0):
                ms = {
                    "route_pair": "first_brier obs_entry pred_entry obs_ego pred_ego obs_actor pred_actor ade energy".split(),
                    "riskXY": ["gap_mae", "cost_mae", "miss2", "false2"],
                    "risk19": [
                        "exit_brier",
                        "exit_ibs",
                        "mc_brier",
                        "mc_ibs",
                        "p_new",
                        "p_open",
                        "p_unknown",
                    ],
                    "ego_risk": [
                        "exit_brier",
                        "exit_ibs",
                        "mc_brier",
                        "mc_ibs",
                        "p_new",
                        "p_open",
                        "p_unknown",
                        "ade",
                        "energy",
                    ],
                }.get(g, MET)
                ms = [m for m in ms if all(m in tab[k][0] for k in names)]
                if not ms:
                    continue

                def panel(k):
                    return np.stack([t.loc[g, ms].values for t in tab[k]], 1)

                a = panel(names[0]) - panel(names[1])
                if len(names) == 4:
                    a -= panel(names[2]) - panel(names[3])
                assert np.isfinite(a).all()
                n = len(a)
                if n < 2:
                    continue
                z = a.mean(1)
                rng = np.random.default_rng(2601)
                boot = np.concatenate([z[rng.integers(n, size=(40, n))].mean(1) for _ in range(50)])
                lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
                for j, m in enumerate(ms):
                    stats.append(
                        [
                            phase,
                            pair,
                            g,
                            m,
                            n,
                            *a[:, :, j].mean(0),
                            z[:, j].mean(),
                            lo[j],
                            hi[j],
                            np.median(z[:, j]),
                            np.sort(z[:, j])[3:].mean() if n > 3 else np.nan,
                        ]
                    )
    if sums:
        pd.concat(sums).to_csv(folder / "summary.csv.gz", index=False)
    pd.DataFrame(
        stats, columns="phase contrast group metric n s17 s29 s43 mean lo hi median omit3".split()
    ).to_csv(folder / "paired.csv.gz", index=False)
    if OUT.name.endswith("linked"):
        reports = []
        for sp in SPLITS:
            if not all((sp, a, s) in dirs for a in ARMS for s in SEEDS):
                continue

            def frame(a):
                tables = [
                    pd.read_csv(dirs[sp, a, s] / "horizon.csv.gz", dtype={"key": str})
                    .set_index(["key", "ticks"])
                    .sort_index()
                    for s in SEEDS
                ]
                for t in tables:
                    assert t.index.equals(tables[0].index) and t.valid_pairs.equals(
                        tables[0].valid_pairs
                    )
                return sum(tables) / len(tables)

            ref = frame("hybrid")
            new = frame("routes")
            assert ref.index.equals(new.index) and ref.valid_pairs.equals(new.valid_pairs)
            for h in (20, 40, 60, 80):
                t = new.index.get_level_values(1) == h
                m = t & (new.valid_pairs > 0)
                diff = (new.brier[m] - ref.brier[m]).to_numpy()
                if not len(diff):
                    continue
                from tf20.report import boot

                reports.append(
                    dict(
                        phase=sp,
                        ticks=h,
                        scenes=len(diff),
                        valid_pairs=int(new.valid_pairs[t].sum()),
                        proposals=int(new.proposals[t].sum()),
                        delta=diff.mean(),
                        lo=boot(diff)[0],
                        hi=boot(diff)[1],
                        observed_both=new.loc[
                            m, ["obs_both_ego_first", "obs_both_actor_first", "obs_both_tie"]
                        ]
                        .sum(axis=1)
                        .mean(),
                    )
                )
        if reports:
            pd.DataFrame(reports).to_csv(folder / "order.csv.gz", index=False)
