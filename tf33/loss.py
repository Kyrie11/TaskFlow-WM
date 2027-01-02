"""Two independent trajectories give unbiased path energy and scalar CRPS estimates."""

import torch

from taskflow.fast_eval import duplicate
from taskflow.model import rollout


def margins(y, p, size, valid):
    # p [S,B,T,N,6]. Use recorded ego geometry for factual scoring only.
    a = y[None, :, :, :1]
    b = p[:, :, :, 1:]
    d = b[..., :2] - a[..., :2]
    t, u = a[..., 2], b[..., 2]
    c = (t - u).cos().abs()
    s = (t - u).sin().abs()
    L, W = size[None, :, None, :1].unbind(-1)
    l, w = size[None, :, None, 1:].unbind(-1)

    def axes(h):
        return (
            (d[..., 0] * h.cos() + d[..., 1] * h.sin()).abs(),
            (-d[..., 0] * h.sin() + d[..., 1] * h.cos()).abs(),
        )

    i, j = axes(t)
    k, r = axes(u)
    v = torch.stack(
        (
            i - 0.5 * (L + c * l + s * w),
            j - 0.5 * (W + s * l + c * w),
            k - 0.5 * (l + c * L + s * W),
            r - 0.5 * (w + s * L + c * W),
        ),
        -1,
    ).amax(-1)
    return v.masked_fill(~valid[None, :, None, 1:], 1e4).amin((2, 3))


def draw(b, S, rng, marks):
    B, _, N, _ = b["x"].shape
    dev = b["x"].device
    d = duplicate(b, S)
    eps = 0.5 * torch.randn((S, B, 20, N, 2), device=dev, generator=rng).flatten(0, 1)
    d["rnd27"] = torch.rand(S * B, 20, N, 2, device=dev, generator=marks)
    d["eps27"] = torch.randn(S * B, 20, N, 11, device=dev, generator=marks)
    return d, eps


def loss(net, b, rng, marks):
    d, noise = draw(b, 2, rng, marks)
    y = b["x"][:, 11:31]
    paths = rollout(net, d, 10, 20, noise=noise)["x"].unflatten(0, (2, len(y)))
    mask = b["valid"][:, 10:31].all(1).clone()
    mask[:, 0] = False

    def n(r):
        return r[..., :2].square().sum(-1).mean(-2).clamp_min(1e-12).sqrt()

    pe = n(paths - y).mean(0) - 0.5 * n(paths[0] - paths[1])

    def avg(z, ok):
        return (z * ok).sum() / ok.sum().clamp_min(1)

    obj = avg((pe * mask).sum(-1) / mask.sum(-1).clamp_min(1), mask.any(-1))
    layer = net.head27.response
    for t, r in layer.targets:
        v = y[:, t + 4, :, 3].repeat(2, 1)
        obj = obj + 0.005 * avg(
            torch.nn.functional.smooth_l1_loss(r, v, reduction="none"),
            mask.repeat(2, 1),
        )
    if layer.arm == "risk":
        c = (2 - margins(y, torch.cat([paths, y[None]]), b["size"], mask)).relu()
        crps = (c[:2] - c[2]).abs().mean(0) - 0.5 * (c[0] - c[1]).abs()
        obj = obj + 0.1 * avg(crps, mask.any(1) & b["valid"][:, 10:31, 0].all(1))
    return obj
