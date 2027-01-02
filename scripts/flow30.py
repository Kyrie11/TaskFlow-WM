"""One queue, one lock, independent archival of incomplete results."""

import sys, os, subprocess, fcntl, time, traceback, queue, threading, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from tf30.config import (
    ARMS,
    check_source,
    ev_batch,
    batch_size,
    D,
    HOME,
    INDEX,
    OUT,
    R,
    REPLICATE,
    SEEDS,
    SPLITS,
    code,
    digest,
    dump,
    parent,
    read,
    signature,
    trials,
)
from tf25.bundle import archives
from tf30.report import summarize


def jobs(phases):
    for p in phases:
        for a in ARMS if p == "val" else REPLICATE:
            for s in SEEDS:
                yield p, a, s


def complete(p, a, s, smoke=False):
    d = OUT / ("smoke" if smoke else p) / f"{a}_{s}"
    try:
        if p != "val" and not complete("val", a, s):
            return False
        m = read(d / "done.json")
        expected = {t + ".csv.gz" for t in trials(a, p)} | ({"head.pt"} if p == "val" else set())
        return (
            m["smoke"] is smoke
            and (m["phase"], m["arm"], m["seed"]) == (p, a, s)
            and m["signature"] == signature(a, s, p)
            and set(m["files"]) == expected
            and all(digest(d / k) == v for k, v in m["files"].items())
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def gpuids():
    ids = os.getenv("GPUS", "0,1").replace(",", " ").split()
    if not ids or len(set(ids)) != len(ids) or not 1 <= int(os.getenv("JOBS", "4")) <= 8:
        raise ValueError("GPUS/JOBS")
    return ids


def doctor():
    from flow22 import validate

    # Exercise module imports and the real CLI parser before filling the GPU queue.
    subprocess.run(
        [sys.executable, "-m", "tf30.train", "--help"], check=True, stdout=subprocess.DEVNULL
    )
    meta = validate(D, INDEX, "matched")
    for sp in ("train", "val"):
        if not (INDEX / (sp + ".npz")).is_file():
            raise FileNotFoundError(INDEX / (sp + ".npz"))
    for s in SEEDS:
        c = read(parent(s, "offset") / "config.json")
        assert c["seed"] == s and c["code_sha"] == code(22)
        assert meta["data_sha"] == c["data_sha"] and meta["index_hash"] == c["index_hash"]
        assert c["train_scenes"] == 3952
        check_source("latent", s)
        check_source("hybrid", s)
    if ev_batch() < 1 or batch_size("joint") < 1:
        raise ValueError("batch size")
    for g in gpuids():
        subprocess.run(
            [
                sys.executable,
                "-c",
                'import torch; print(torch.cuda.get_device_name(0)); torch.ones(1,device="cuda")',
            ],
            check=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=g),
        )
    print("data", D, "index", INDEX, "output", OUT, "legacy fingerprints OK", flush=True)


def log_tail(path, limit=8192):
    try:
        with path.open("rb") as log:
            size = log.seek(0, os.SEEK_END)
            log.seek(max(0, size - limit))
            return log.read().decode("utf-8", errors="replace").rstrip()
    except OSError as exc:
        return f"Cannot read {path}: {exc}"


def work(phases, smoke=False, pilot=False):
    q = queue.Queue()
    for p, a, s in jobs(phases):
        if smoke and s != 17:
            continue
        if pilot and (
            s != 17
            or a not in ("latent", "hybrid", "unpriced", "free", "factor", "joint", "memory")
        ):
            continue
        if not smoke and complete(p, a, s):
            continue
        q.put((p, a, s))
    errors = []
    console = threading.Lock()

    def emit(message):
        with console:
            print(message, flush=True)

    def runner(gpu):
        while True:
            try:
                p, a, s = q.get_nowait()
            except queue.Empty:
                return
            d = OUT / ("smoke" if smoke else p) / f"{a}_{s}"
            try:
                if d.exists():
                    d.rename(d.with_name(d.name + ".old." + str(time.time_ns())))
                d.mkdir(parents=True)
                emit(f"launch {gpu} {d}")
                with (d / "log.txt").open("w") as log:
                    subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "tf31.smoke" if smoke else "tf30.train",
                            a,
                            str(s),
                            p,
                            str(d),
                            str(int(smoke)),
                        ],
                        check=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    )
                if not complete(p, a, s, smoke):
                    raise RuntimeError(f"Missing or inconsistent job outputs in {d}")
                emit(f"ok {d}")
            except Exception as exc:
                errors.append(str(d))
                log_path = d / "log.txt"
                cause = (
                    f"exit {exc.returncode}"
                    if isinstance(exc, subprocess.CalledProcessError)
                    else traceback.format_exc().rstrip()
                )
                emit(
                    f"FAILED {a}_{s} phase={p} GPU={gpu} {cause}\nlog: {log_path}\n{log_tail(log_path)}"
                )

    threads = [
        threading.Thread(target=runner, args=(g,))
        for _ in range(int(os.getenv("JOBS", "4")))
        for g in gpuids()
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("failed", errors, flush=True)
    return not errors


def replication_requested():
    # A marker from an older version must not authorize ID/OOD evaluation.
    try:
        marker = read(OUT / "replication.json")
        return (
            marker["code"] == code(30)
            and marker["arms"] == REPLICATE
            and marker.get("batches") == [batch_size("joint"), ev_batch()]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def pack():
    folder = OUT / ("upload_" + str(time.time_ns()))
    folder.mkdir()
    phases = SPLITS if replication_requested() else ["val"]
    dirs = {}
    missing = []
    brief = []
    for p, a, s in jobs(phases):
        d = OUT / p / f"{a}_{s}"
        if complete(p, a, s):
            dirs[p, a, s] = d
            brief.append((str((d / "done.json").relative_to(R)), (d / "done.json").read_bytes()))
        else:
            missing.append(str(d.relative_to(R)))
    meta = dict(
        run=OUT.name,
        expected=len(dirs) + len(missing),
        complete=len(dirs),
        missing=missing,
        code=code(30),
        phases=phases,
        partial=bool(missing),
    )
    try:
        summarize(dirs, folder)
    except Exception:
        meta.update(partial=True, report_error=traceback.format_exc())
        traceback.print_exc()
    for p in [*OUT.glob("*/*/log.txt"), *OUT.glob("*.log")]:
        if ".old." not in str(p):
            brief.append((str(p.relative_to(R)) + ".tail", log_tail(p, 8192).encode("utf-8")))
    meta["selection"] = "92 validation keys excluded before reporting, see done.json"
    for p in folder.glob("*.csv.gz"):
        brief.append((OUT.name + "/report/" + p.name, p.read_bytes()))

    def scenes():
        for (p, a, s), d in dirs.items():
            for t in trials(a, p):
                f = d / (t + ".csv.gz")
                yield str(f.relative_to(R)), f.read_bytes()

    stem = "R30"
    meta["details"] = archives(folder, stem + "-scenes", scenes())
    dump(folder / "bundle.json", meta)
    brief.append((OUT.name + "/report/bundle.json", (folder / "bundle.json").read_bytes()))
    meta["reports"] = archives(folder, stem + "-report", brief)
    for item in meta["reports"] + meta["details"]:
        with zipfile.ZipFile(folder / item["name"]) as z:
            assert z.testzip() is None
    dump(OUT / "latest.json", dict(meta, folder=str(folder)))
    print("upload", folder, "complete", len(dirs), "missing", missing)
    return not meta["partial"]


def main(cmd):
    if cmd == "plan":
        print("adapter batch", batch_size("joint"), "evaluation", ev_batch())
        print("home", HOME, "GPU", gpuids(), "per GPU", os.getenv("JOBS", "4"), "arms", ARMS)
        for p in SPLITS:
            print(
                p,
                len(list(jobs([p]))),
                "jobs",
                sum(len(trials(a, p)) for _, a, _ in jobs([p])),
                "tables",
            )
        return True
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if cmd == "pack":
            return pack()
        if cmd == "doctor":
            doctor()
            return True
        if cmd not in ("pilot", "smoke", "all", "resume", "replicate"):
            raise ValueError(cmd)
        doctor()
        if cmd == "pilot":
            return work(["val"], pilot=True)
        if cmd in ("all", "smoke"):
            ok = work(["val"], True)
            if not ok or cmd == "smoke":
                return ok
        if cmd == "replicate":
            missing = [f"{a}_{s}" for p, a, s in jobs(["val"]) if not complete(p, a, s)]
            if missing:
                raise RuntimeError(f"Invalid validation prerequisites {missing}. Run bash scripts/start31.sh audit for details")
            dump(
                OUT / "replication.json",
                dict(arms=REPLICATE, code=code(30), batches=[batch_size("joint"), ev_batch()]),
            )
        ok = work(["val"], False) if cmd != "replicate" else True
        if ok and (cmd == "replicate" or replication_requested()):
            ok = work(SPLITS[1:], False)
        return pack() and ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
