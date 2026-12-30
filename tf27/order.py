"""Observable first footprint entry by horizon. Both nonentries remain censored for order."""

import torch
from taskflow.features import unit, perp, dot


def arrivals(paths, points, size, both=False):
    # S,B,T,N,6. Return S,B,N,K including 'no entry by horizon'.
    def when(q, sz):
        d = points[None, :, None] - q[..., None, :2]
        h = unit(q[..., None, 2])
        extent = sz[None, :, None, :, None, :] / 2 + 0.5
        inside = (dot(d, h).abs() <= extent[..., 0]) & (dot(d, perp(h)).abs() <= extent[..., 1])
        return (~inside.long().cummax(2).values.bool()).sum(2)

    ego = when(paths[:, :, :, :1], size[:, :1])
    actor = when(paths, size)
    if both:
        yes = actor < paths.shape[2]
        ego_yes = ego < paths.shape[2]
        return torch.where(
            yes & ego_yes,
            3 + (actor < ego).long() + 2 * (ego == actor).long(),
            ego_yes.long() + 2 * yes.long(),
        )
    return torch.where(ego < actor, 1, torch.where(actor < ego, 2, 3 * (actor < paths.shape[2]).long()))


def order_scores(y, s, size, routes):
    m = routes[..., 4] > 0

    def one(q):
        return torch.nn.functional.one_hot(arrivals(q, routes[..., :2], size), 4).float()

    truth = one(y[None])[0]
    prob = one(s).mean(0)

    def mean(w):
        return (w * m).sum(-1) / m.sum(-1).clamp_min(1)

    return dict(
        first_brier=mean(((prob - truth).square() - prob * (1 - prob) / (len(s) - 1)).sum(-1)),
        obs_entry=mean(1 - truth[..., 0]),
        pred_entry=mean(1 - prob[..., 0]),
        obs_ego=mean(truth[..., 1]),
        pred_ego=mean(prob[..., 1]),
        obs_actor=mean(truth[..., 2]),
        pred_actor=mean(prob[..., 2]),
    )
