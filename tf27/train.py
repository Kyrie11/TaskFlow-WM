import os, sys, time, itertools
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
from .config import *
from .model import build, auxiliary, changed_series, METRICS, Flow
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
    return b, q


@torch.no_grad()
def check(net, b, init):
    net.eval()
    h = net.head27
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
            torch.where(g["front_mask"] & (g["front_gap"] <= 60), g["front_index"] + 1, 0).masked_fill(
                ~g["lane_ok"], -1
            )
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
    scale = {"raw": (1.0, 1.0), "aHalf": (0.5, 1.0), "kHalf": (1.0, 0.5), "quarter": (0.25, 0.25)}.get(
        test, (0.5, 0.5)
    )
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
        gap = ((x[:, 0:1, :2] - x[..., :2]) * torch.stack([x[..., 2].cos(), x[..., 2].sin()], -1)).sum(
            -1
        ) - 0.5 * (b["size"][..., 0] + b["size"][:, 0:1, 0])
        g["tight20"] = g["moving_front"] & (
            gap - 2 - 2.2 * x[..., 3] + x[:, 0:1, 3] * (x[..., 2] - x[:, 0:1, 2]).cos() < 0
        )
        g["ego_risk"] = g["risk19"] & lead
        from .resources import catalog

        geo = geometry(x, b["valid"][:, 10], b)[1]
        roles, possible = catalog(
            x, b["valid"][:, 10], {k: w for k, w in b.items() if k != "route27"}, geo
        )
        g["rear_ego"] = valid & geo["rear_mask"] & (geo["rear_index"] == 0)
        g["side_ego"] = valid & (((roles[:, :, 4:6, 2:4] == 1).any(-1)) & possible[:, :, 4:6]).any(-1)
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
        outcome = torch.stack([~hit.any(1), hit.any(1) & ~new, new, torch.zeros_like(new)], -1).float()
        lostrate = lost[:, :, -1].float().mean(0)
        pred = torch.cat(
            [1 - pred.sum(-1, keepdim=True) - lostrate[..., None], pred, lostrate[..., None]], -1
        )
        cdf = cdf.masked_fill(lost, 0.0).mean(0)
        vals["mc_brier"] = ((pred - outcome).square() - pred * (1 - pred) / 7).sum(-1)
        vals["mc_ibs"] = ((cdf - hit.float().cummax(1).values).square() - cdf * (1 - cdf) / 7).mean(1)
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
        if "route27" in q:
            from .order import order_scores

            g["route_pair"] = g["riskXY"] & (q["route27"][..., 4] > 0).any(-1)
            vals.update(order_scores(y, s, b["size"], q["route27"]))
        if isinstance(net, Flow) and test == "normal":
            from .intervention import compare

            vals.update(compare(net, d, noise, B))
        yy = y.cpu().numpy()

        def clearance(u):
            a = torch.as_tensor(gaps(yy, u, b["size"].cpu().numpy()), device=y.device)
            return a.masked_fill(~valid[:, 1:], 1e4).amin(1)

        obs = clearance(yy)
        sim = clearance(r["x"].cpu().numpy())
        vals["gap_mae"] = (obs - sim).abs()[:, None].expand_as(valid)
        vals["cost_mae"] = ((2 - obs).relu() - (2 - sim).relu()).abs()[:, None].expand_as(valid)
        vals["miss2"] = ((obs <= 2) & (sim > 2)).float()[:, None].expand_as(valid)
        vals["false2"] = ((obs > 2) & (sim <= 2)).float()[:, None].expand_as(valid)
        mat = torch.stack(list(vals.values()), -1).double()
        w = torch.stack(list(g.values()), 1).double()
        count = w.sum(-1)
        value = (
            torch.cat([count[..., None], (w @ mat) / count[..., None].clamp_min(1)], -1).cpu().numpy()
        )
        assert np.isfinite(value).all()
        for sid, frame in zip(b["sid"], value):
            for group, row in zip(g, frame):
                if row[0] > 0:
                    rows.append([key(sid), group, *row])
    tab = pd.DataFrame(rows, columns=["key", "group", "actors", *vals])
    special = {
        "riskXY": ["cost_mae", "gap_mae", "miss2", "false2"],
        "risk19": [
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
    return tab


def run(arm, seed, phase, out, smoke):
    begin = time.time()
    cfg = read(parent(seed, "offset") / "config.json")
    a = SimpleNamespace(**cfg)
    a.data = str(D)
    a.index = str(INDEX)
    a.workers = 0 if smoke else int(os.getenv("WORKERS", "1"))
    setup(seed, "cuda")
    if arm in NEURAL:
        a.batch = min(a.batch, 16)
        a.eval_batch = 4
    train = data(a, "train", True)
    assert a.train_ids_sha == cfg["train_ids_sha"]
    dl = data(a, phase)
    if OUT.name.endswith("linked"):
        from .routes import attach

        attach(train, "train")
        attach(dl, phase)
    weights = torch.load(source(seed) / "last.pt", map_location="cpu", weights_only=True)["state"]
    net = build(a, arm, weights).cuda()
    head = net.head27
    state = net if arm in NEURAL else head
    b, _ = batch(net, next(iter(dl)))
    check(net, b, True)
    if phase != "val":
        state.load_state_dict(
            torch.load(OUT / "val" / f"{arm}_{seed}" / "head.pt", map_location="cpu", weights_only=True)
        )
    elif arm not in BASE:
        setup(seed + 23000, "cuda")
        opt = torch.optim.AdamW(state.parameters(), lr=0.002)
        for epoch in range(1 if smoke else 12 if arm == "long" else 6):
            net.eval()
            state.train()
            log = []
            for raw in itertools.islice(train, 2 if smoke else None):
                b, q = batch(net, raw)
                opt.zero_grad(set_to_none=True)
                loss, _ = train_loss(net, b, 10, 20, "measurement")
                aux = auxiliary(head, q, b) if arm in NEURAL else loss.new_zeros(())
                (loss + aux).backward()
                norm = torch.nn.utils.clip_grad_norm_(state.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
                log.append([float(loss), float(aux), float(norm)])
            print("epoch", epoch + 1, "motion,aux,grad", np.mean(log, axis=0), flush=True)
        for k, v in weights.items() if arm not in NEURAL else []:
            assert torch.equal(net.state_dict()[k].cpu(), v), k
    check(net, b, False)
    if phase == "val":
        torch.save(state.state_dict(), out / "head.pt")
    names = []
    for t in trials(arm, phase):
        df = evaluate(net, dl, t, smoke)
        block = df[df.group == "all"].set_index("key").sort_index()
        if not smoke:
            assert block.index.is_unique and len(block) > 0
            if phase == "val":
                assert len(block) == 459 and block.actors.sum() == 7330
                if arm in BASE and t in ("normal", "raw"):
                    ref = pd.read_csv(
                        R / "round25/jobs" / f"{arm}_{seed}" / "normal.csv.gz", dtype={"key": str}
                    )
                    ref = ref[ref.group == "all"].set_index("key").sort_index()
                    assert block.index.equals(ref.index)
                    for j in ("ade", "jerk", "energy", "onset_ibs_mc_corrected"):
                        v = (
                            j + "50"
                            if j in ("energy", "onset_ibs_mc_corrected") and t == "normal"
                            else j
                        )
                        np.testing.assert_allclose(block[j], ref[v], rtol=2e-4, atol=2e-5)
        dst = out / f"{t}.csv.gz"
        df.to_csv(dst, index=False, float_format="%.9g")
        names.append(dst)
        print("eval", t, len(block), flush=True)
    if OUT.name.endswith("linked"):
        from .horizon import stress

        f = out / "horizon.csv.gz"
        stress(net, phase, smoke).to_csv(f, index=False)
        names.append(f)
    if phase == "val":
        names.append(out / "head.pt")
    dump(
        out / "done.json",
        dict(
            arm=arm,
            seed=seed,
            phase=phase,
            smoke=smoke,
            code=code(27),
            signature=signature(arm, seed, phase),
            files={p.name: digest(p) for p in names},
            elapsed=time.time() - begin,
            peak_mb=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), bool(int(sys.argv[5])))
