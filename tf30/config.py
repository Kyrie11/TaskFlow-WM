"""Matched adapters on unmodified V29 checkpoints plus the pointer-price falsification."""

from tf29.config import (
    HOME,
    R,
    D,
    INDEX,
    SEEDS,
    SPLITS,
    parent,
    read,
    dump,
    digest,
    code,
    OUT as OLD,
    signature as signature29,
)
import hashlib, os
from functools import lru_cache

OUT = R / "round30"
ADAPT = ["free", "factor", "joint", "memory", "forget", "sample"]
COPY = ["latent", "hybrid"]
ARMS = [*COPY, "unpriced", *ADAPT]
REPLICATE = ARMS
EXTRA = {
    "hybrid": ["noPointerV", "noReset"],
    "unpriced": ["onlyOpen"],
    "joint": ["factorize", "noOld", "noTarget", "noCV"],
    "memory": ["clear"],
    "sample": ["mean"],
}


def trials(a, p):
    return ["normal"] + [
        k
        for k in EXTRA.get(a, [])
        if p == "val"
        or k in ("noPointerV", "noReset", "onlyOpen", "factorize", "noOld", "noCV", "clear", "mean")
    ]


def batch_size(arm):
    return int(os.getenv("BATCH", "32")) if arm in ADAPT else 16


def ev_batch():
    return int(os.getenv("EVAL_BATCH", "8"))


def src(a, s):
    return OLD / "val" / f"{'hybrid' if a == 'hybrid' else 'latent'}_{s}"


@lru_cache(None)
def check_source(a, s):
    d = src(a, s)
    f = read(d / "done.json")
    assert (f["arm"], f["seed"], f["code"], f["smoke"], f["phase"]) == (
        a,
        s,
        code(29),
        False,
        "val",
    )
    assert (
        f["signature"] == signature29(a, s, "val")
        and digest(d / "head.pt") == f["files"]["head.pt"]
    )
    assert len(f["monitor_keys"]) == 92
    return f


def signature(a, s, p):
    files = [
        parent(s, "offset") / "config.json",
        D / "manifest.json",
        INDEX / "cohort.json",
        INDEX / "train.npz",
        INDEX / (p + ".npz"),
    ]
    if a != "unpriced":
        files.extend([src(a, s) / "head.pt", src(a, s) / "done.json"])
    if p != "val":
        files.append(OUT / "val" / f"{a}_{s}" / "head.pt")
    return hashlib.sha256(
        repr((code(30), a, s, p, batch_size(a), ev_batch())).encode()
        + b"".join(bytes.fromhex(digest(x)) for x in files)
    ).hexdigest()
