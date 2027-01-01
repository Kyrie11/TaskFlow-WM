"""Fixed 92-scene selection panel from validation, completely separate from tests."""

import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from taskflow.model import rollout
from taskflow.fast_eval import duplicate
from tf22.risk import key


def monitor_loader(loader, smoke):
    ds = loader.dataset
    order = sorted(range(len(ds)), key=lambda i: key(str(ds.aux["sid"][i])))
    ix = order[: 1 if smoke else 92]
    return DataLoader(Subset(ds, ix), batch_size=4, num_workers=0), {
        key(str(ds.aux["sid"][i])) for i in ix
    }


@torch.no_grad()
def measure(net, loader, batch):
    device = next(net.parameters()).device
    rng = torch.Generator(device=device).manual_seed(2991)
    net.eval()
    net.head27.record = False
    net.head27.test = "normal"
    scores = []
    for raw in loader:
        b, _ = batch(net, raw)
        valid = b["valid"][:, 10:31].all(1).clone()
        valid[:, 0] = False
        B, N = valid.shape
        y = b["x"][:, 11:31, :, :2]
        z = rollout(net, b, 10, 20)["x"][..., :2]
        d = duplicate(b, 4)
        d["rnd27"] = torch.rand(4 * B, 20, N, 2, device=device, generator=rng)
        d["eps27"] = torch.randn(4 * B, 20, N, 11, device=device, generator=rng)
        noise = 0.5 * torch.randn(4 * B, 20, N, 2, device=device, generator=rng)
        w = rollout(net, d, 10, 20, noise=noise)["x"][..., :2].unflatten(0, (4, B))

        def norm(a):
            return a.square().sum(-1).mean(-2).sqrt()

        pe = norm(w - y).mean(0) - sum(norm(w[i] - w[j]) for i in range(4) for j in range(i)) / 12
        value = 0.5 * ((z - y).norm(dim=-1).mean(1) + pe)
        scores.extend(
            ((value * valid).sum(1) / valid.sum(1).clamp_min(1))[valid.any(1)].cpu().tolist()
        )
    if not scores or not np.isfinite(scores).all():
        raise ValueError("invalid selection score")
    return float(np.mean(scores))
