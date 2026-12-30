"""Matched 12-epoch arms. V27 code and caches are immutable."""

from tf27.config import HOME, R, D, INDEX, read, dump, source, parent, SEEDS, SPLITS, digest, code
import hashlib

OUT = R / "round28"
PAIR = ["pairCtx", "pairNow", "pairSingle", "pairMem", "pairDelta"]
OPEN = ["slow", "center", "slowD0", "openV"]
ARMS = ["context", "latent", "geometry", "hybrid", *OPEN, *PAIR]
REPLICATE = ARMS
EXTRA = {
    "hybrid": ["onlyOpen", "noReset", "noEvent", "noExec", "noD", "noK"],
    "geometry": ["onlyOpen"],
    "slow": ["noD", "noK"],
    "pairMem": ["refresh", "noMix", "noPair"],
    "pairCtx": ["noMix"],
    "pairDelta": ["zeroDelta", "flipDelta", "noMix"],
}


def trials(a, p):
    return ["normal"] + [
        k
        for k in EXTRA.get(a, [])
        if p == "val"
        or k in ("onlyOpen", "noMix", "refresh", "zeroDelta", "noReset", "noExec", "noEvent")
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
        (code(28) + a + str(s) + p + "epochs12").encode()
        + b"".join(bytes.fromhex(digest(x)) for x in files)
    ).hexdigest()
