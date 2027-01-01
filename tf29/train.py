import argparse, os, time, itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from taskflow.model import train_loss, rollout
from taskflow.physics import inverse_target
from taskflow.common import setup, move
from taskflow.fast_eval import duplicate
from tf22.model import prepare, event_targets
from tf21.experiment import data, measures
from tf21.model import temporal
from tf22.risk import gaps, key
from .config import (
    ARMS,
    D,
    INDEX,
    OUT,
    PAIR,
    SEEDS,
    SPLITS,
    code,
    digest,
    dump,
    parent,
    read,
    signature,
    trials,
)
from tf27.model import auxiliary, changed_series, METRICS, Flow
from .model import Flow29
from .select import monitor_loader, measure
from .outcomes import score, physical_loss
from tf28.metrics import metrics
from tf28.pair import supervise
from taskflow.features_v11 import geometry


def batch(net, raw):
    device = next(net.parameters()).device
    d = move(raw, device)
    if isinstance(net, Flow):
        b = {k: w for k, w in d.items() if not k.startswith("q_")}
        q = {k[2:]: w for k, w in d.items() if k.startswith("q_")}
    else:
        b, q, _ = prepare(net, d)
    if "route27" in q and net.head27.arm == "routes":
        b["route27"] = q["route27"]
    b["initial26"] = q["series"][:, 10]
    b["stable26"] = (q["series"][:, 8:11] == b["initial26"][:, None]).all(1)
    b["eligible26"] = b["stable26"] & (b["initial26"] > 0) & b["valid"][:, 10]
    b["eligible26"][:, 0] = False
    b["past_front29"] = q["series"][:, :11].clone()
    return b, q


@torch.no_grad()
def check(net, b, init):
    net.eval()
    r = rollout(net, b, 10, 20)
    assert torch.isfinite(r["x"]).all()
    _, act, _, _ = inverse_target(b["x"][:, 10:30, 0], b["x"][:, 11:31, 0])
    prefix = dict(b, x=b["x"][:, :11], valid=b["valid"][:, :11])
    other = rollout(net, prefix, 10, 20, ego_actions=act)
    torch.testing.assert_close(r["x"], other["x"])
    torch.testing.assert_close(
        rollout(net, prefix, 10, 1, ego_actions=-act)["mu"][:, 0, 1:], r["mu"][:, 0, 1:]
    )


def observed(d, h, sim):
    if hasattr(h, "obs"):
        return torch.stack(h.obs[1:], 1)
    rows = []
    for j in range(19):
        g = geometry(sim[:, j], d["valid"][:, 10], d)[1]
        rows.append(
            torch.where(
                g["front_mask"] & (g["front_gap"] <= 60), g["front_index"] + 1, 0
            ).masked_fill(~g["lane_ok"], -1)
        )
    return torch.stack(rows, 1)


@torch.no_grad()
def evaluate(net, dl, test, smoke):
    net.eval()
    h = net.head27
    h.test = test
    device = next(net.parameters()).device
    rng = torch.Generator(device=device).manual_seed(17)
    ur = torch.Generator(device=device).manual_seed(2601)
    scale = {
        "raw": (1.0, 1.0),
        "aHalf": (0.5, 1.0),
        "kHalf": (1.0, 0.5),
        "quarter": (0.25, 0.25),
    }.get(test, (0.5, 0.5))
    rows = []
    for raw in itertools.islice(dl, 1 if smoke else None):
        b, q = batch(net, raw)
        y = b["x"][:, 11:31]
        valid = b["valid"][:, 10:31].all(1)
        valid[:, 0] = False
        B, N = valid.shape
        h.record = False
        r = rollout(net, b, 10, 20)
        h.record = True
        d = duplicate(b, 8)
        noise = torch.randn(8, B, 20, N, 2, device=device, generator=rng)
        noise = (noise * noise.new_tensor(scale)).flatten(0, 1)
        d["rnd27"] = torch.rand(8 * B, 20, N, 2, generator=ur, device=device)
        d["eps27"] = torch.randn(8 * B, 20, N, 11, generator=ur, device=device)
        if test in ("ar", "arReset"):
            d["ar27"] = noise
            noise = None
        flat = rollout(net, d, 10, 20, noise=noise)["x"]
        s = flat.unflatten(0, (8, B))
        h.record = False
        series = observed(d, h, flat)
        diag = getattr(h, "diag", [])
        vals = measures(r["x"], y, r["pre"], valid[:, None].expand(-1, 20, -1), s)
        vals.update(temporal(s, y, b["x"][:, 10]))
        ev, risk, vis = event_targets(q, b, 19)
        hit = ev & risk
        new = (hit & (q["series"][:, 11:30] > 0)).any(1)
        lead = (q["anchor"] == 1) & (b["x"][:, 10, :, 3] > 1)
        g = {
            "all": valid,
            "moving_front": valid & lead,
            "exit_new": valid & new,
            "exit_open": valid & hit.any(1) & ~new,
            "stable": valid & vis[:, -1] & ~hit.any(1),
            "risk19": valid & (vis[:, -1] | hit.any(1)),
            "riskXY": valid & b["valid"][:, 10:31, 0].all(1)[:, None],
        }
        x = b["x"][:, 10]
        gap = (
            (x[:, 0:1, :2] - x[..., :2]) * torch.stack([x[..., 2].cos(), x[..., 2].sin()], -1)
        ).sum(-1) - 0.5 * (b["size"][..., 0] + b["size"][:, 0:1, 0])
        g["tight20"] = g["moving_front"] & (
            gap - 2 - 2.2 * x[..., 3] + x[:, 0:1, 3] * (x[..., 2] - x[:, 0:1, 2]).cos() < 0
        )
        g["ego_risk"] = g["risk19"] & lead
        from tf28.pair import read_pair

        pressure = read_pair(x, b["size"], b["initial26"])[..., -1]
        g["pressure_up"] = valid & b["eligible26"] & (pressure > 1e-4)
        g["pressure_down"] = valid & b["eligible26"] & (pressure < -1e-4)
        g["tight_eligible"] = g["tight20"] & b["eligible26"]
        from tf27.resources import catalog

        geo = geometry(x, b["valid"][:, 10], b)[1]
        roles, possible = catalog(
            x, b["valid"][:, 10], {k: w for k, w in b.items() if k != "route27"}, geo
        )
        g["rear_ego"] = valid & geo["rear_mask"] & (geo["rear_index"] == 0)
        g["side_ego"] = valid & (((roles[:, :, 4:6, 2:4] == 1).any(-1)) & possible[:, :, 4:6]).any(
            -1
        )
        g["several"] = valid & (possible[:, :, 1:].sum(-1) >= 3)
        # Compare observable transitions on actual rollouts, never latent cause vs front label.
        draws = changed_series(series, d["initial26"]).unflatten(0, (8, B))
        end = draws.sum(2)
        assert (end.sum(-1) <= 1).all()
        cdf = draws.sum(-1).cumsum(2)
        unknown = (series.unflatten(0, (8, B)) < 0).long().cummax(2).values.bool() & (cdf == 0)
        lost = unknown.long().cummax(2).values.bool()
        end = draws.masked_fill(lost[..., None], 0.0).sum(2)
        pred = end.mean(0)
        outcome = torch.stack(
            [~hit.any(1), hit.any(1) & ~new, new, torch.zeros_like(new)], -1
        ).float()
        lostrate = lost[:, :, -1].float().mean(0)
        pred = torch.cat(
            [1 - pred.sum(-1, keepdim=True) - lostrate[..., None], pred, lostrate[..., None]], -1
        )
        cdf = cdf.masked_fill(lost, 0.0).mean(0)
        vals["mc_brier"] = ((pred - outcome).square() - pred * (1 - pred) / 7).sum(-1)
        vals["mc_ibs"] = ((cdf - hit.float().cummax(1).values).square() - cdf * (1 - cdf) / 7).mean(
            1
        )
        vals["p_new"] = pred[..., 2]
        vals["p_open"] = pred[..., 1]
        vals["p_unknown"] = lostrate
        vals["true_new"] = outcome[..., 2]
        vals["true_open"] = outcome[..., 1]
        if getattr(h, "gains", []):
            for k, w in zip(
                ("bias_logit", "k_logit", "d_logit"),
                torch.stack(h.gains, 1).unflatten(0, (8, B)).mean((0, 2)).unbind(-1),
            ):
                vals[k] = w
        if diag:
            D = torch.stack(diag, 1).unflatten(0, (8, B))
            for k, w in zip(METRICS, D.mean((0, 2)).unbind(-1)):
                vals[k] = w
            vals["multiple"] = (D[..., 0].sum(2) >= 2).float().mean(0)
        vals.update(metrics(h, s, y, B, hit, outcome))
        b["rear_initial29"] = geo["rear_mask"]
        score(h, b, q, hit, g, y, s, vals)
        if isinstance(net, Flow) and test == "normal":
            from tf27.intervention import compare

            vals.update(compare(net, d, noise, B))
        yy = y.cpu().numpy()

        def clearance(u):
            a = torch.as_tensor(gaps(yy, u, b["size"].cpu().numpy()), device=y.device)
            return a.masked_fill(~valid[:, 1:], 1e4).amin(1)

        obs = clearance(yy)
        sim = clearance(r["x"].cpu().numpy())
        # Ground-truth ego against sampled others, conditioned on logged ego.
        # Brier correction for a binary empirical probability from 8 draws.
        sampled = torch.stack([clearance(path) for path in s.cpu().numpy()])
        near = (sampled <= 2).float().mean(0)
        actual = (obs <= 2).float()
        for name, metric in {
            "near_brier": (near - actual).square() - near * (1 - near) / (len(s) - 1),
            "near_pred": near,
            "near_obs": actual,
            "expected_cost_mae": ((2 - sampled).relu().mean(0) - (2 - obs).relu()).abs(),
        }.items():
            vals[name] = metric[:, None].expand_as(valid)
        vals["gap_mae"] = (obs - sim).abs()[:, None].expand_as(valid)
        vals["cost_mae"] = ((2 - obs).relu() - (2 - sim).relu()).abs()[:, None].expand_as(valid)
        vals["miss2"] = ((obs <= 2) & (sim > 2)).float()[:, None].expand_as(valid)
        vals["false2"] = ((obs > 2) & (sim <= 2)).float()[:, None].expand_as(valid)
        mat = torch.stack(list(vals.values()), -1).double()
        w = torch.stack(list(g.values()), 1).double()
        count = w.sum(-1)
        value = (
            torch.cat([count[..., None], (w @ mat) / count[..., None].clamp_min(1)], -1)
            .cpu()
            .numpy()
        )
        assert np.isfinite(value).all()
        for sid, frame in zip(b["sid"], value):
            for group, row in zip(g, frame):
                if row[0] > 0:
                    rows.append([key(sid), group, *row])
    tab = pd.DataFrame(rows, columns=["key", "group", "actors", *vals])
    special = {
        "riskXY": [
            "near_brier",
            "near_pred",
            "near_obs",
            "expected_cost_mae",
            "cost_mae",
            "gap_mae",
            "miss2",
            "false2",
        ],
        "risk19": [
            "head_brier",
            "head_ibs",
            "timing_gain",
            "head_exit",
            "head_new",
            "exit_brier",
            "exit_ibs",
            "mc_brier",
            "mc_ibs",
            "p_new",
            "p_open",
            "p_unknown",
            "true_new",
            "true_open",
        ],
    }
    special["route_pair"] = (
        "first_brier obs_entry pred_entry obs_ego pred_ego obs_actor pred_actor".split()
    )
    for group, ms in special.items():
        mask = tab.group.isin([group, "ego_risk"] if group == "risk19" else [group])
        tab.loc[~mask, [m for m in ms if m in tab]] = np.nan
    tab.loc[
        ~tab.group.isin(
            [
                "physical",
                "pressure_onset",
                "pressure_release",
                "two_sided",
                "aligned_open",
                "all_open_exits",
            ]
        ),
        ["phys_ibs", "phys_end", "phys_prob", "phys_brier"],
    ] = np.nan
    for col in ("phys_head_ibs", "phys_head_end", "phys_gap", "phys_timing_gain"):
        if col in tab:
            tab.loc[
                ~tab.group.isin(
                    [
                        "physical",
                        "pressure_onset",
                        "pressure_release",
                        "two_sided",
                        "aligned_open",
                        "all_open_exits",
                    ]
                ),
                col,
            ] = np.nan
    return tab


def run(arm, seed, phase, out, smoke, *, cpu_smoke=False):
    if cpu_smoke and not smoke:
        raise ValueError("CPU is only supported for smoke tests")
    device = "cpu" if cpu_smoke else "cuda"
    begin = time.time()
    cfg = read(parent(seed, "offset") / "config.json")
    a = SimpleNamespace(**cfg)
    a.data = str(D)
    a.index = str(INDEX)
    a.workers = 0 if smoke else int(os.getenv("WORKERS", "1"))
    setup(seed, device)
    a.batch = min(a.batch, 16)
    a.eval_batch = 4
    train = data(a, "train", True)
    assert a.train_ids_sha == cfg["train_ids_sha"]
    dl = data(a, phase)
    net = Flow29(arm, a.hidden).to(device)
    head = net.head27
    state = net
    b, _ = batch(net, next(iter(dl)))
    check(net, b, True)
    epoch_info = []
    selected = None
    omitted = set()
    if phase != "val":
        state.load_state_dict(
            torch.load(
                OUT / "val" / f"{arm}_{seed}" / "head.pt", map_location="cpu", weights_only=True
            )
        )
    else:
        setup(seed + 23000, device)
        select, omitted = monitor_loader(dl, smoke)
        best = float("inf")
        opt = torch.optim.AdamW(state.parameters(), lr=0.0008)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=0.00008)
        for epoch in range(1 if smoke else 12):
            net.eval()
            state.train()
            log = []
            for raw in itertools.islice(train, 2 if smoke else None):
                b, q = batch(net, raw)
                opt.zero_grad(set_to_none=True)
                loss, _ = train_loss(net, b, 10, 20, "measurement")
                aux = auxiliary(head, q, b)
                if arm in PAIR:
                    aux = aux + 0.1 * supervise(head, q, b)
                    if arm in ("physRead", "physMix"):
                        aux = aux + 0.1 * physical_loss(head, b)
                (loss + aux).backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    state.parameters(), 2.0, error_if_nonfinite=True
                )
                opt.step()
                log.append([float(loss.detach()), float(aux.detach()), float(norm)])
            monitor = measure(net, select, batch)
            stats = np.mean(log, axis=0)
            if not np.isfinite(stats).all():
                raise RuntimeError("nonfinite training metrics")
            epoch_info.append(
                dict(
                    epoch=epoch + 1,
                    lr=opt.param_groups[0]["lr"],
                    monitor=monitor,
                    motion=float(stats[0]),
                    aux=float(stats[1]),
                    grad=float(stats[2]),
                    peak_grad=max(r[-1] for r in log),
                )
            )
            if monitor < best:
                best = monitor
                selected = epoch + 1
                torch.save(state.state_dict(), out / "head.pt")
            print("epoch", epoch_info[-1], "selected", selected, flush=True)
            schedule.step()
        state.load_state_dict(torch.load(out / "head.pt", map_location="cpu", weights_only=True))
    check(net, b, False)

    names = []
    for t in trials(arm, phase):
        df = evaluate(net, dl, t, smoke)
        block = df[df.group == "all"].set_index("key").sort_index()
        if not smoke:
            assert block.index.is_unique and len(block) > 0
            if phase == "val":
                assert len(block) == 459 and block.actors.sum() == 7330
            assert len(block) == dict(val=459, test_id=751, test_ood=4070)[phase]
        if phase == "val" and not smoke:
            df = df[~df.key.isin(omitted)]
            assert (df.group == "all").sum() >= 367
        dst = out / f"{t}.csv.gz"
        df.to_csv(dst, index=False, float_format="%.9g")
        names.append(dst)
        print("eval", t, len(block), flush=True)
    if phase == "val":
        names.append(out / "head.pt")
    dump(
        out / "done.json",
        dict(
            arm=arm,
            seed=seed,
            phase=phase,
            smoke=smoke,
            code=code(29),
            selected=selected,
            curve=epoch_info,
            monitor_keys=sorted(omitted),
            signature=signature(arm, seed, phase),
            files={p.name: digest(p) for p in names},
            elapsed=time.time() - begin,
            device=device,
            peak_mb=0.0 if cpu_smoke else torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate one V29 job")
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("phase", choices=SPLITS)
    parser.add_argument("out", type=Path)
    parser.add_argument("smoke", type=int, choices=(0, 1))
    parser.add_argument("--cpu-smoke", action="store_true", help="CPU integration tests only")
    args = parser.parse_args()
    run(args.arm, args.seed, args.phase, args.out, bool(args.smoke), cpu_smoke=args.cpu_smoke)


if __name__ == "__main__":
    main()
