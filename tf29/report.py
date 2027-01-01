"""Strict matched panels, scene bootstrap after averaging seeds."""

from .config import ARMS, EXTRA, REPLICATE, SEEDS, SPLITS, trials
import pandas as pd, numpy as np

PAIRS = """hybrid latent
hybrid center
pairNow hybrid
pairNow latent
pairNow context
pairNow center
pairNow pairMem
pairNow pairCtx
pairNow uniform
pairNow clock
clock uniform
bridge pairNow
joint pairNow
window joint
delta window
physRead window
physMix physRead
physMix pairNow
physMix center
life window
soft window
life soft
life pairNow
life center"""
for a, tests in EXTRA.items():
    for t in tests:
        PAIRS += "\n" + a + ":" + t + " " + a
MET = "bridge_used feasible_prefix delta_norm recovery mass_age complete_mass timeout_mass pair_abs mix_abs direct_delta_abs delta_used pair_enabled path_energy gate_rate law_complete law_interrupt enter leave rebind same_renew law_tv anchor_jump stale aba any_reset ade energy speed fde jerk jerk8 onset_ibs_mc_corrected onset_time_mae onset_pred onset_miss_mass onset_false_mass reset multiple exposure acceleration_effect branch_abs branch_dv branch_da branch_switch branch_switch_abs".split()


def summarize(dirs, folder):
    timing = []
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
                        .assign(
                            scenes=q.size(), actors=q.actors.sum(), arm=name, seed=s, phase=phase
                        )
                        .reset_index()
                    )
                    cells.append(t.set_index(["group", "key"]).sort_index())
                if len(cells) != 3:
                    continue
                if not all(t.actors.equals(cells[0].actors) for t in cells):
                    raise ValueError(name + " seed mismatch")
                tab[name] = cells
        for name, cells in tab.items():
            for metric, groups in [
                ("timing_gain", ["risk19", "ego_risk"]),
                ("phys_timing_gain", ["physical", "pressure_onset", "pressure_release"]),
            ]:
                if metric not in cells[0]:
                    continue
                for g in groups:
                    if g not in cells[0].index.get_level_values(0):
                        continue
                    panel_values = np.stack([c.loc[g, metric].to_numpy() for c in cells], 1)
                    assert np.isfinite(panel_values).all()
                    n = len(panel_values)
                    if n < 2:
                        continue
                    y = panel_values.mean(1)
                    rng = np.random.default_rng(2601)
                    samples = np.concatenate(
                        [y[rng.integers(n, size=(40, n))].mean(1) for _ in range(50)]
                    )
                    timing.append(
                        [
                            phase,
                            name,
                            g,
                            metric,
                            n,
                            *panel_values.mean(0),
                            y.mean(),
                            *np.quantile(samples, [0.025, 0.975]),
                        ]
                    )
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
                        "timing_gain",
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
                        "timing_gain",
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
                if g in (
                    "physical",
                    "pressure_onset",
                    "pressure_release",
                    "two_sided",
                    "aligned_open",
                    "all_open_exits",
                ):
                    ms = ms + [
                        "phys_ibs",
                        "phys_end",
                        "phys_prob",
                        "phys_brier",
                        "phys_head_ibs",
                        "phys_timing_gain",
                        "phys_head_end",
                        "phys_gap",
                    ]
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
    pd.DataFrame(timing, columns="phase arm group metric n s17 s29 s43 mean lo hi".split()).to_csv(
        folder / "timing.csv.gz", index=False
    )
    if sums:
        pd.concat(sums).to_csv(folder / "summary.csv.gz", index=False)
    pd.DataFrame(
        stats, columns="phase contrast group metric n s17 s29 s43 mean lo hi median omit3".split()
    ).to_csv(folder / "paired.csv.gz", index=False)
