"""Frozen-checkpoint, matched-budget experiments. No ID/OOD fitting."""

import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from taskflow.common import setup
from taskflow.model import train_loss
from tf21.experiment import data
from tf29.select import measure, monitor_loader
from tf29.train import batch
from tf30.config import INDEX, SEEDS, D, R, code, digest, dump, parent, read, signature
from tf30.config import OUT as SOURCE
from tf30.model import Flow30

from .metrics import TOL, evaluate
from .model import ARMS, Net, auxiliary
from .replay import Replay

ROOT = R / "round32"
BACKBONES = ("latent", "replay", "clock")
EPOCHS = 4


def path(phase, arm, seed):
    return ROOT / phase / f"{arm}_{seed}"


def src(arm, seed):
    return SOURCE / "val" / f"{'hybrid' if arm == 'replay' else 'latent'}_{seed}"


def weights(seed, arm):
    folder = src(arm, seed)
    meta = read(folder / "done.json")
    base = "hybrid" if arm == "replay" else "latent"
    if (meta["arm"], meta["seed"], meta["smoke"], meta["code"], meta["phase"]) != (
        base,
        seed,
        False,
        code(30),
        "val",
    ):
        raise RuntimeError("invalid source " + str(folder))
    if (
        meta["signature"] != signature(base, seed, "val")
        or digest(folder / "head.pt") != meta["files"]["head.pt"]
    ):
        raise RuntimeError("signature mismatch " + str(folder))
    return meta


def stamp(phase, arm, seed):
    folder = src(arm, seed)
    data = {
        "code": code(32),
        "phase": phase,
        "arm": arm,
        "seed": seed,
        "source": digest(folder / "head.pt"),
        "setup": digest(folder / "done.json"),
        "index": digest(INDEX / (phase + ".npz")),
        "batch": int(os.getenv("TRAIN_BATCH", "32")),
        "eval": 8,
    }
    if phase != "val" and arm in ARMS:
        data["adapter"] = digest(path("val", arm, seed) / "adapter.pt")
    return data


def compatible(saved, current):
    # The two audited source trees are pinned outside the .py hash to avoid
    # a self-referential checksum. Never accept a third tree by prefix/version.
    if saved == current:
        return True
    pair = read(Path(__file__).with_name("compat.json"))
    return (saved, current) == (pair["original"], pair["patched"])


def complete(phase, arm, seed, *, current_only=False):
    try:
        d = path(phase, arm, seed)
        meta = read(d / "done.json")
        expected = {"scenes.csv.gz"}
        if phase == "val" and arm in ARMS:
            expected.add("adapter.pt")
        want = stamp(phase, arm, seed)
        saved = meta["stamp"]
        if saved != want:
            if current_only or not compatible(saved["code"], want["code"]):
                return False
            if saved != dict(want, code=saved["code"]):
                return False
        if arm == "replay":
            if not 0 <= meta["fidelity"] <= TOL:
                return False
            if saved == want:
                checks = meta["fidelity_checks"]
                if (
                    set(checks) != {"none", "both"}
                    or any(
                        not 0 <= v["maximum"] <= TOL or v["batches"] < 1
                        for v in checks.values()
                    )
                    or meta["fidelity"] != max(v["maximum"] for v in checks.values())
                ):
                    return False
        return set(meta["files"]) == expected and all(
            digest(d / k) == v for k, v in meta["files"].items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def load(arm, hidden, seed, dev):
    if arm == "replay":
        net = Replay(hidden)
    elif arm in ARMS:
        net = Net(arm, hidden)
    elif arm in ("latent", "clock"):
        net = Flow30("latent", hidden)
    else:
        raise ValueError(arm)
    pretrained = torch.load(
        src(arm, seed) / "head.pt", map_location="cpu", weights_only=True
    )
    missing, extra = net.load_state_dict(pretrained, strict=False)
    if extra or set(missing) != {
        k for k in net.state_dict() if k.startswith("head27.response.")
    }:
        raise RuntimeError((missing, extra))
    return net.to(dev).eval()


def run(phase, arm, seed, *, cpu_test=False):
    if phase not in ("val", "test_id", "test_ood") or seed not in SEEDS:
        raise ValueError("split or seed")
    start = time.monotonic()
    dev = "cpu" if cpu_test else "cuda"
    setup(seed, dev)
    cfg = read(parent(seed, "offset") / "config.json")
    a = SimpleNamespace(**cfg)
    a.data = str(D)
    a.index = str(INDEX)
    a.batch = int(os.getenv("TRAIN_BATCH", "32"))
    a.eval_batch = 8
    a.workers = 0 if cpu_test else int(os.getenv("WORKERS", "1"))
    folder = (
        path(phase, arm, seed)
        if not cpu_test
        else ROOT / "synthetic" / phase / f"{arm}_{seed}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    if not cpu_test:
        meta = weights(seed, arm)
    dl = data(a, phase)
    net = load(arm, a.hidden, seed, dev)
    head = net.head27
    curve = []
    omit = set()
    files = []
    if phase == "val":
        sel, omit = monitor_loader(dl, False)
        if cpu_test:
            omit = set()
        elif len(omit) != 92 or omit != set(meta["monitor_keys"]):
            raise ValueError("validation panel")
    if arm in ARMS:
        layer = head.response
        if phase == "val":
            train = data(a, "train", True)
            if a.train_ids_sha != cfg["train_ids_sha"]:
                raise ValueError("training keys")
            setup(10000 + seed, dev)
            opt = torch.optim.AdamW(layer.parameters(), lr=8e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, EPOCHS, eta_min=8e-5
            )
            best = float("inf")
            for epoch in range(1 if cpu_test else EPOCHS):
                net.eval()
                layer.train()
                head.test = "normal"
                head.record = False
                for raw in train:
                    b, q = batch(net, raw)
                    opt.zero_grad(set_to_none=True)
                    main, _ = train_loss(net, b, 10, 20, "measurement")
                    aux = auxiliary(head, b, q)
                    (main + aux).backward()
                    torch.nn.utils.clip_grad_norm_(
                        layer.parameters(), 2.0, error_if_nonfinite=True
                    )
                    opt.step()
                    if cpu_test:
                        break
                net.eval()
                value = measure(net, sel, batch)
                curve.append(value)
                print(epoch + 1, value, flush=True)
                if value < best:
                    torch.save(layer.state_dict(), folder / "adapter.pt")
                    best = value
                sched.step()
            files.append("adapter.pt")
        checkpoint = folder if phase == "val" else path("val", arm, seed)
        if phase != "val" and not complete("val", arm, seed):
            raise RuntimeError("missing val")
        layer.load_state_dict(
            torch.load(checkpoint / "adapter.pt", map_location=dev, weights_only=True)
        )
    tab, err = evaluate(net, dl, arm, omit, cpu_test)
    if arm != "clock" and not cpu_test:
        want = {"val": 367, "test_id": 751, "test_ood": 4070}[phase]
        if (
            not (tab[tab.group.eq("all")].groupby("model").size() == want).all()
            or tab.empty
        ):
            raise ValueError("scene counts")
    if not math.isfinite(err) or err > TOL:
        raise RuntimeError(
            f"tape fidelity failed: {err}. Do not interpret this intervention."
        )
    tab.to_csv(folder / "scenes.csv.gz", index=False, float_format="%.10g")
    files.append("scenes.csv.gz")
    if not cpu_test:
        dump(
            folder / "done.json",
            {
                "stamp": stamp(phase, arm, seed),
                "curve": curve,
                "selected": 1 + curve.index(min(curve)) if curve else None,
                "fidelity": err,
                "fidelity_checks": getattr(head, "fidelity_checks", {}),
                "legacy_diagnostic": getattr(head, "legacy_checks", {}),
                "seconds": time.monotonic() - start,
                "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                "files": {k: digest(folder / k) for k in files},
            },
        )
    print("ok", phase, arm, len(tab), "fidelity", err, flush=True)
    return tab


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
