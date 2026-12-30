"""R27 deliberately leaves taskflow and tf20..26 unchanged."""

from pathlib import Path
from tf22.common import HOME, R, code
from tf23.config import read, dump
from tf25.config import parent, SEEDS
import hashlib, os

OUT = R / "round27"
D = HOME / "data/womd_v11_matched"
INDEX = R / "index15"
BASE = ["strong"]
PLAN = ["bias", "damp", "both", "gain", "freeSpeed", "speedAnchor"]
NEURAL = [
    "context",
    "fresh",
    "pin",
    "geometry",
    "value",
    "exec",
    "event",
    "hybrid",
    "relative",
    "fixed",
    "direct",
    "noGRU",
    "long",
    "discover",
    "latent",
    "memoryless",
]
ARMS = BASE + PLAN + NEURAL
SPLITS = ["val", "test_id", "test_ood"]
REPLICATE = [
    "strong",
    "bias",
    "both",
    "gain",
    "freeSpeed",
    "speedAnchor",
    "context",
    "fresh",
    "geometry",
    "value",
    "exec",
    "event",
    "hybrid",
    "relative",
]
EXTRA = {
    "hybrid": [
        "noReset",
        "noExec",
        "noEvent",
        "flip",
        "wrong",
        "noV",
        "noBias",
        "ar",
        "arReset",
        "quarter",
        "raw",
        "noNoiseState",
        "noPreference",
        "noExecution",
        "noConflict",
        "noGap",
        "recenter",
        "p32",
        "noPointerV",
        "noCtrlV",
        "noMarkV",
    ],
    "context": ["ar", "quarter", "raw"],
    "relative": ["noAlt"],
    "gain": ["noD", "noK"],
    "speedAnchor": ["recenter"],
}
if os.getenv("TF_ROUTES") == "1":
    OUT = R / "round27_linked"
    NEURAL.append("routes")
    ARMS = ["hybrid", "routes"]
    REPLICATE = ARMS
    EXTRA = {"routes": ["noConflict"]}


def trials(arm, phase):
    return ["normal"] + (EXTRA.get(arm, []) if phase == "val" else [])


def source(seed):
    return R / "round25/jobs" / f"offset_{seed}"


def signature(arm, seed, phase):
    p = source(seed)
    files = [
        p / "done.json",
        p / "last.pt",
        parent(seed, "offset") / "config.json",
        D / "manifest.json",
        INDEX / "cohort.json",
    ]
    if OUT.name.endswith("linked"):
        files.append(R / "round27_routes" / "ready.json")
    if phase != "val":
        files.append(OUT / "val" / f"{arm}_{seed}" / "head.pt")
    return hashlib.sha256(
        (code(27) + arm + str(seed) + phase).encode() + b"".join(x.read_bytes() for x in files)
    ).hexdigest()


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
