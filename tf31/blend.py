"""Global simplex stacking. Solve a train-only Brier projection on five candidates."""

import numpy as np
import torch


def solve(gram, n):
    a = gram.cpu().numpy()[:n, :n].copy()
    a += np.eye(n) * 1.0e-9 * max(1.0, a.trace())
    best = np.inf
    result = None
    for bits in range(1, 1 << n):
        idx = [k for k in range(n) if (bits >> k) & 1]
        c = np.linalg.solve(a[np.ix_(idx, idx)], np.ones(len(idx)))
        if np.min(c) < 0:
            continue
        w = np.zeros(len(gram))
        w[idx] = c / c.sum()
        score = w[:n] @ a @ w[:n]
        if score < best:
            best, result = score, w
    if result is None:
        raise ValueError("invalid simplex fit")
    return torch.as_tensor(result, dtype=torch.float32, device=gram.device)
