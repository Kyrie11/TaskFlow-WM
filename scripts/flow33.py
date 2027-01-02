"""Bounded GPU queues. Preserve historical artifacts and verify all outputs before packaging."""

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
from tf33.model import ARMS
from tf33.report import summarize
from tf33.train import ROOT, complete, path, weights


def jobs(ph):
    return [(ph, arm, s) for arm in ("latent", *ARMS) for s in SEEDS]


def plan(confirm=False):
    return (
        [(p, "audit", 17) for p in SPLITS]
        + jobs("val")
        + ([j for p in SPLITS[1:] for j in jobs(p)] if confirm else [])
    )


def logs(p, a, s):
    return ROOT / "logs" / f"{p}_{a}_{s}.log"


def pool(todo, cap):
    devices = flow30.gpuids()
    if not 1 <= cap <= 8:
        raise ValueError("JOBS must be between 1 and 8 per GPU")
    q = queue.Queue()
    for task in todo:
        if not complete(*task):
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
                cmd = ["tf33.train", p, a, str(s)]
                folder = path(p, a, s)
                if folder.exists():
                    folder.rename(
                        folder.with_name(
                            folder.name + ".archive." + str(time.time_ns())
                        )
                    )
                if log.exists():
                    log.rename(
                        log.with_name(log.name + ".archive." + str(time.time_ns()))
                    )
                with log.open("w") as f:
                    subprocess.run(
                        [sys.executable, "-u", "-m", *cmd],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    )
                if not complete(p, a, s):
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
    flag = ROOT / "confirm.json"
    requested = flag.exists() and read(flag).get("code") == code(33)
    todo = plan(requested)
    folder = ROOT / ("upload_" + str(time.time_ns()))
    folder.mkdir()
    missing = []
    brief = []
    detail = []
    errors = []
    frames = {}
    actions = {}
    for j in todo:
        p, a, s = j
        key = f"{p}/{a}_{s}/"
        d = path(*j)
        f = logs(*j)
        if f.exists():
            brief.append((key + "log.txt", flow30.log_tail(f).encode()))
        if not complete(*j):
            missing.append(j)
            continue
        brief.append((key + "done.json", (d / "done.json").read_bytes()))
        f = d / "scenes.csv.gz"
        frames[j] = pd.read_csv(f, dtype={"key": str})
        (brief if a == "audit" else detail).append((key + f.name, f.read_bytes()))
        f = d / "sensitivity.csv.gz"
        if f.name in read(d / "done.json")["files"]:
            actions[j] = pd.read_csv(f, dtype={"key": str})
            brief.append((key + f.name, f.read_bytes()))
    try:
        for k, t in summarize(frames, actions).items():
            brief.append((k + ".csv", t.to_csv(index=False).encode()))
            if k == "gates":
                print(t[t.right == "latent"].to_string(index=False))
    except Exception:  # noqa: BLE001 - publish a partial archive with traceback
        errors.append(traceback.format_exc())
    meta = {
        "folder": str(folder),
        "expected": len(todo),
        "complete": len(frames),
        "missing": missing,
        "errors": errors,
        "code": code(33),
    }
    meta["details"] = archives(folder, "R33-scenes", detail)
    brief.append(("bundle.json", json.dumps(meta, indent=2).encode()))
    meta["reports"] = archives(folder, "R33-report", brief)
    for item in meta["reports"] + meta["details"]:
        with zipfile.ZipFile(folder / item["name"]) as z:
            if z.testzip() is not None:
                raise RuntimeError("bad ZIP")
    dump(folder / "upload.json", meta)
    # Single optional transport archive, plus separately usable small volumes.
    combined = folder / "R33-upload.zip"
    with zipfile.ZipFile(combined, "w", compression=zipfile.ZIP_STORED) as dest:
        dest.write(folder / "upload.json", "upload.json")
        for item in meta["reports"] + meta["details"]:
            dest.write(folder / item["name"], item["name"])
    with zipfile.ZipFile(combined) as z:
        if z.testzip() is not None:
            raise RuntimeError("bad transport archive")
    meta["transport"] = str(combined)
    print("upload one file", combined)
    dump(ROOT / "latest.json", meta)
    print(
        "upload",
        folder,
        "complete",
        len(frames),
        "of",
        len(todo),
        "missing",
        missing,
        "errors",
        errors,
        flush=True,
    )
    return not missing and not errors


def main(cmd):
    if cmd not in ("plan", "audit", "all", "confirm", "pack"):
        raise ValueError(cmd)
    gpus = flow30.gpuids()
    slots = int(os.getenv("JOBS", "8"))
    if int(os.getenv("TRAIN_BATCH", "32")) < 1:
        raise ValueError("TRAIN_BATCH")
    print(
        "GPU",
        gpus,
        "per GPU",
        slots,
        "all",
        len(plan()),
        "with confirm",
        len(plan(True)),
    )
    if cmd == "plan":
        return True
    ROOT.mkdir(parents=True, exist_ok=True)
    R30.mkdir(parents=True, exist_ok=True)
    with (ROOT / "lock").open("a") as a, (R30 / "lock").open("a") as b:
        for fd in (a, b):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if cmd == "pack":
            return pack()
        for s in SEEDS:
            weights(s, "latent")
        if cmd == "audit":
            print("Source latent checkpoints OK")
            return True
        if cmd == "confirm":
            if not all(complete(*j) for j in plan()):
                raise RuntimeError("complete all before confirm")
            dump(ROOT / "confirm.json", {"code": code(33)})
        ok = pool(plan(cmd == "confirm"), slots)
        return pack() and ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
