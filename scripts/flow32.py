"""Bounded GPU queues. Preserve historical artifacts and bundle the probe alongside the new results."""

import fcntl
import json
import os
import queue
import subprocess
import sys
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from scripts import flow30
from tf25.bundle import archives
from tf30.config import OUT as R30
from tf30.config import SEEDS, SPLITS, code, dump, read
from tf31 import run as probe
from tf31.router import paired
from tf31.value import selection
from tf32.model import ARMS
from tf32.report import summarize
from tf32.train import ROOT, complete, path, weights


def jobs(phase):
    if phase == "probe":
        return [(phase, "recover", s) for s in SEEDS]
    arms = ("latent", "replay", *ARMS) if phase == "val" else ("latent", *ARMS)
    return [(phase, a, s) for a in arms for s in SEEDS]


def valid(p, a, s):
    return probe.done(s) if p == "probe" else complete(p, a, s)


def prepare():
    for s in SEEDS:
        for a in ("latent", "replay", "joint"):
            if a == "joint":
                if not flow30.complete("val", a, s):
                    raise ValueError(f"invalid joint_{s} source")
            else:
                weights(s, a)
    print("Verified frozen checkpoints and data signatures")


def logs(p, a, s):
    return ROOT / "logs" / f"{p}_{a}_{s}.log"


def pool(todo, cap):
    devices = flow30.gpuids()
    if not 1 <= cap <= 8:
        raise ValueError("JOBS must be between 1 and 8 per GPU")
    q = queue.Queue()
    for task in todo:
        if not valid(*task):
            q.put(task)
    if not q.qsize():
        return True
    (ROOT / "logs").mkdir(exist_ok=True)

    def worker(gpu):
        ok = True
        while True:
            try:
                p, a, s = q.get_nowait()
            except queue.Empty:
                return ok
            log = logs(p, a, s)
            print("launch", gpu, p, a, s, flush=True)
            try:
                if p == "probe":
                    cmd = ["tf31.run", str(s)]
                    folder = probe.ROOT / str(s)
                else:
                    cmd = ["tf32.train", p, a, str(s)]
                    folder = path(p, a, s)
                if folder.exists():
                    folder.rename(
                        folder.with_name(
                            folder.name + ".archive." + str(time.time_ns())
                        )
                    )
                with log.open("w") as f:
                    subprocess.run(
                        [sys.executable, "-u", "-m", *cmd],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    )
                if not valid(p, a, s):
                    raise RuntimeError("incomplete result")
                print("done", gpu, p, a, s, flush=True)
            except Exception:  # noqa: BLE001 - log the traceback, retain other jobs and fail the run
                print(
                    "failed",
                    log,
                    traceback.format_exc(),
                    flow30.log_tail(log),
                    flush=True,
                )
                ok = False

    slots = (devices * cap)[: q.qsize()]
    with ThreadPoolExecutor(max_workers=len(slots)) as ex:
        return all(list(ex.map(worker, slots)))


def pack():
    folder = ROOT / ("upload_" + str(time.time_ns()))
    folder.mkdir()
    phases = (
        ["val"]
        if (ROOT / "val_requested.json").exists()
        or (ROOT / "val" / "latent_17").exists()
        else []
    )
    if (ROOT / "confirm.json").exists() and read(ROOT / "confirm.json").get(
        "code"
    ) == code(32):
        phases += SPLITS[1:]
    todo = (
        jobs("probe")
        + [("val", "clock", 17), ("test_id", "clock", 17), ("test_ood", "clock", 17)]
        + [job for phase in phases for job in jobs(phase)]
    )
    good = []
    missing = []
    brief = []
    frames = {}
    details = []
    probes = []
    errors = []
    for p, a, s in todo:
        log = logs(p, a, s)
        if log.exists():
            brief.append(("logs/" + log.name, flow30.log_tail(log).encode()))
        if not valid(p, a, s):
            missing.append([p, a, s])
            continue
        d = probe.ROOT / str(s) if p == "probe" else path(p, a, s)
        name = f"{p}/{a}_{s}/"
        good.append([p, a, s])
        brief.append((name + "done.json", (d / "done.json").read_bytes()))
        if p == "probe":
            probes.append(d)
            for k in ("selector.csv.gz", "scores.csv.gz", "weights.npz"):
                brief.append((name + k, (d / k).read_bytes()))
        else:
            f = d / "scenes.csv.gz"
            frames[p, a, s] = pd.read_csv(f, dtype={"key": str})
            details.append((name + f.name, f))
    if len(probes) == 3:
        try:
            tabs = [
                pd.read_csv(d / "scores.csv.gz", dtype={"key": str}) for d in probes
            ]
            choices = [
                pd.read_csv(d / "selector.csv.gz", dtype={"key": str}).set_index("key")
                for d in probes
            ]
            for name, t in (
                ("summary", probe.summary(tabs)),
                ("selector", paired(choices)),
                ("value", selection(tabs)),
            ):
                brief.append(("probe/" + name + ".csv", t.to_csv(index=False).encode()))
        except Exception:  # noqa: BLE001 - log the traceback, retain other jobs and fail the run
            errors.append(traceback.format_exc())
    try:
        for name, t in summarize(frames).items():
            brief.append((name + ".csv", t.to_csv(index=False).encode()))
    except Exception:  # noqa: BLE001 - log the traceback, retain other jobs and fail the run
        errors.append(traceback.format_exc())
    bundle = {
        "code": code(32),
        "folder": str(folder),
        "complete": len(good),
        "expected": len(todo),
        "missing": missing,
        "errors": errors,
    }
    bundle["details"] = archives(
        folder, "R32-scenes", ((name, f.read_bytes()) for name, f in details)
    )
    brief.append(("bundle.json", json.dumps(bundle, indent=2).encode()))
    bundle["reports"] = archives(folder, "R32-report", brief)
    for part in bundle["details"] + bundle["reports"]:
        with zipfile.ZipFile(folder / part["name"]) as z:
            if z.testzip() is not None:
                raise RuntimeError("archive verification failed")
    dump(folder / "upload.json", bundle)
    dump(ROOT / "latest.json", bundle)
    print(
        "upload",
        folder,
        "complete",
        len(good),
        "of",
        len(todo),
        "missing",
        missing,
        "errors",
        errors,
        flush=True,
    )
    return not errors and not missing


def main(cmd):
    if cmd not in ("plan", "audit", "all", "recover", "pack", "confirm"):
        raise ValueError(cmd)
    devices = flow30.gpuids()
    jobs_per_gpu = int(os.getenv("JOBS", "8"))
    if int(os.getenv("TRAIN_BATCH", "32")) < 1:
        raise ValueError("TRAIN_BATCH")
    print(
        "GPUs",
        devices,
        "per GPU",
        jobs_per_gpu,
        "validation jobs",
        len(jobs("val")),
        "plus 3 clocks and 3 cached probes",
    )
    if cmd == "plan":
        return True
    ROOT.mkdir(parents=True, exist_ok=True)
    probe.ROOT.mkdir(parents=True, exist_ok=True)
    R30.mkdir(parents=True, exist_ok=True)
    with (
        (ROOT / "lock").open("a") as lock,
        (probe.ROOT / "lock").open("a") as legacy,
        (R30 / "lock").open("a") as src,
    ):
        for h in (lock, legacy, src):
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if cmd == "pack":
            return pack()
        if cmd == "audit":
            prepare()
            print("Cached probes", [(s, probe.done(s)) for s in SEEDS])
            return True
        if cmd == "all":
            dump(ROOT / "val_requested.json", {"code": code(32)})
        try:
            prepare()
            if cmd == "confirm":
                if not all(valid(*t) for t in jobs("val")):
                    raise RuntimeError("Run all and check the validation gates first")
                dump(ROOT / "confirm.json", {"code": code(32)})
                ok = pool(jobs("test_id") + jobs("test_ood"), jobs_per_gpu)
            else:
                ok = pool(jobs("probe"), 1)
                ok = (
                    pool([(ph, "clock", 17) for ph in SPLITS], min(jobs_per_gpu, 2))
                    and ok
                )
                if cmd == "all":
                    ok = pool(jobs("val"), jobs_per_gpu) and ok
        except Exception:  # noqa: BLE001 - log the traceback, retain other jobs and fail the run
            traceback.print_exc()
            ok = False
        full = pack()
        return ok and full


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
