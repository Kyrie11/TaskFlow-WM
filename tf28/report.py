"""Strict matched panels, scene bootstrap after averaging seeds."""

from .config import ARMS, EXTRA, REPLICATE, SEEDS, SPLITS, trials
import pandas as pd, numpy as np

PAIRS = """latent context
hybrid context
hybrid latent
geometry context
geometry latent
slow latent
slow context
slow center
slow slowD0
geometry slow
openV slow
hybrid openV
hybrid geometry
hybrid geometry openV slow
pairCtx context
pairMem context
pairDelta context
pairMem pairSingle
pairSingle pairCtx
pairMem pairCtx
pairMem pairNow
pairNow pairCtx
pairDelta pairMem
pairDelta pairCtx
pairMem:noMix pairCtx:noMix
pairMem pairMem:noMix pairCtx pairCtx:noMix"""
for a, tests in EXTRA.items():
    for t in tests:
        PAIRS += "\n" + a + ":" + t + " " + a
MET = "pair_abs mix_abs direct_delta_abs delta_used pair_enabled path_energy gate_rate law_complete law_interrupt enter leave rebind same_renew law_tv anchor_jump stale aba any_reset ade energy speed fde jerk jerk8 onset_ibs_mc_corrected onset_time_mae onset_pred onset_miss_mass onset_false_mass reset multiple exposure acceleration_effect branch_abs branch_dv branch_da branch_switch branch_switch_abs".split()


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
                    "riskXY": [
                        "near_brier",
                        "near_pred",
                        "near_obs",
                        "expected_cost_mae",
                        "gap_mae",
                        "cost_mae",
                        "miss2",
                        "false2",
                    ],
                    "risk19": [
                        "head_brier",
                        "head_ibs",
                        "head_exit",
                        "head_new",
                        "path_energy",
                        "ade",
                        "energy",
                        "exit_brier",
                        "exit_ibs",
                        "mc_brier",
                        "mc_ibs",
                        "p_new",
                        "p_open",
                        "p_unknown",
                    ],
                    "ego_risk": [
                        "head_brier",
                        "head_ibs",
                        "head_exit",
                        "head_new",
                        "path_energy",
                        "ade",
                        "energy",
                        "exit_brier",
                        "exit_ibs",
                        "mc_brier",
                        "mc_ibs",
                        "p_new",
                        "p_open",
                        "p_unknown",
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
