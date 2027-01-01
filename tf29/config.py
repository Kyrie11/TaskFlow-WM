"""V29 changes only the new module tree. The historical fingerprints stay valid."""

import hashlib
from tf28.config import HOME, R, D, INDEX, SEEDS, SPLITS, parent, read, dump, digest, code

OUT = R / "round29"
PAIR = [
    "pairCtx",
    "pairNow",
    "pairMem",
    "uniform",
    "clock",
    "bridge",
    "joint",
    "window",
    "delta",
    "life",
    "soft",
    "physRead",
    "physMix",
]
ARMS = ["context", "latent", "hybrid", "center", *PAIR]
REPLICATE = ARMS
EXTRA = {
    "hybrid": ["onlyOpen"],
    "pairNow": ["noMix", "noPair", "constant"],
    "bridge": ["refresh"],
    "window": ["noWindow"],
    "delta": ["zeroDelta", "flipDelta"],
    "life": ["noLife", "noDeadline", "newAge"],
    "soft": ["noLife"],
    "physMix": ["noMix", "laneGate"],
}


def trials(a, p):
    return ["normal"] + [
        k for k in EXTRA.get(a, []) if p == "val" or k not in ("flipDelta", "newAge", "noPair")
    ]


def signature(a, s, p):
    files = [
        parent(s, "offset") / "config.json",
        D / "manifest.json",
        INDEX / "cohort.json",
        INDEX / "train.npz",
        INDEX / (p + ".npz"),
    ]
    if p != "val":
        files.append(OUT / "val" / f"{a}_{s}" / "head.pt")
    return hashlib.sha256(
        (code(29) + a + str(s) + p).encode() + b"".join(bytes.fromhex(digest(x)) for x in files)
    ).hexdigest()
