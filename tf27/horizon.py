"""8 s out-of-training-horizon stress test on prefix-generated candidate pairs."""

import numpy as np, pandas as pd, torch
from .config import INDEX, D, R
from taskflow.data import Scenes
from taskflow.model import rollout
from taskflow.fast_eval import duplicate
from tf22.risk import key
from .order import arrivals


@torch.no_grad()
def stress(net, sp, smoke):
    device = next(net.parameters()).device
    ds = Scenes(D, sp)
    with np.load(R / "round27_routes" / (sp + ".npz")) as f:
        route = f["route27"]
        ids = f["ids"]
        sid = f["sid"]
    assert len(ds) == len(sid)
    rng = torch.Generator(device=device).manual_seed(2709)
    net.eval()
    head = net.head27
    head.test = "normal"
    head.record = False
    rows = []
    for i in np.flatnonzero((route[..., 4] > 0).any((1, 2))):
        a = ds[int(i)]
        assert a["sid"] == sid[i] and np.array_equal(a["ids"], ids[i])
        b = {
            k: torch.as_tensor(v, device=device)[None]
            for k, v in a.items()
            if k not in ("sid", "layout")
        }
        r = torch.as_tensor(route[i], device=device)[None]
        if head.arm == "routes":
            b["route27"] = r
        if b["x"].shape[1] < 91:
            raise RuntimeError("8s evaluation needs 91-frame shards")
        n = 8
        N = len(ids[i])
        d = duplicate(b, n)
        d["rnd27"] = torch.rand(n, 80, N, 2, generator=rng, device=device)
        d["eps27"] = torch.randn(n, 80, N, 11, generator=rng, device=device)
        z = 0.5 * torch.randn(n, 80, N, 2, generator=rng, device=device)
        pred = rollout(net, d, 10, 80, noise=z)["x"][:, None]
        for h in (20, 40, 60, 80):
            valid = b["valid"][:, 10 : 11 + h].all(1)
            keep = (r[..., 4] > 0) & valid[..., None] & valid[:, 0, None, None]

            def code(y):
                return torch.nn.functional.one_hot(arrivals(y, r[..., :2], b["size"], True), 6).float()

            true = code(b["x"][None, :, 11 : 11 + h])[0]
            p = code(pred[:, :, :h]).mean(0)
            score = ((p - true).square() - p * (1 - p) / (n - 1)).sum(-1)
            counts = [int(keep.sum()), int((r[..., 4] > 0).sum())]

            def value(u):
                return float(u[keep].mean()) if counts[0] else np.nan

            rows.append(
                [
                    key(str(sid[i])),
                    h,
                    *counts,
                    value(score),
                    *[value(t[..., k]) for t in (true, p) for k in range(6)],
                ]
            )
        if smoke:
            break
    names = ["none", "only_ego", "only_actor", "both_ego_first", "both_actor_first", "both_tie"]
    return pd.DataFrame(
        rows,
        columns=["key", "ticks", "valid_pairs", "proposals", "brier"]
        + [s + "_" + k for s in ["obs", "pred"] for k in names],
    )
