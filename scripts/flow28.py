"""One queue, one lock, independent archival of incomplete results."""

import sys, os, subprocess, fcntl, time, traceback, queue, threading, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from tf28.config import (
    ARMS, D, HOME, INDEX, OUT, R, REPLICATE, SEEDS, SPLITS, code, digest, dump, parent,
    read, signature, trials,
)
from tf25.bundle import archives
from tf28.report import summarize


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
    if not ids or len(set(ids)) != len(ids) or int(os.getenv("JOBS", "2")) < 1:
        raise ValueError("GPUS/JOBS")
    return ids


def doctor():
    from flow22 import validate

    # Exercise module imports and the real CLI parser before filling the GPU queue.
    subprocess.run(
        [sys.executable, "-m", "tf28.train", "--help"], check=True, stdout=subprocess.DEVNULL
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
            s != 17 or a not in ("context", "slow", "hybrid", "pairCtx", "pairMem", "pairDelta")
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
                            "tf28.train",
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
                    f"exit {exc.returncode}" if isinstance(exc, subprocess.CalledProcessError)
                    else traceback.format_exc().rstrip()
                )
                emit(
                    f"FAILED {a}_{s} phase={p} GPU={gpu} {cause}\n"
                    f"log: {log_path}\n{log_tail(log_path)}"
                )

    threads = [
        threading.Thread(target=runner, args=(g,))
        for _ in range(int(os.getenv("JOBS", "2")))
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
        return marker["code"] == code(28) and marker["arms"] == REPLICATE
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
        code=code(28),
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
    meta["support"] = "see V27"
    coverage = OUT / "coverage.json"
    ready = R / "round27_routes" / "ready.json"
    good = False
    if coverage.exists() and ready.exists():
        try:
            m = read(coverage)
            good = (
                m["code"] == code(28)
                and m["manifest"] == digest(D / "manifest.json")
                and m["ready"] == digest(ready)
                and set(m["files"]) == {"coverage.csv", "pairs.csv.gz"}
                and all(digest(OUT / f) == h for f, h in m["files"].items())
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            # Coverage is optional. Preserve the main results and record the problem.
            meta["coverage_error"] = str(exc)
            print(f"Skipping invalid coverage results: {exc}", flush=True)
    meta["coverage"] = "verified" if good else "absent or stale"
    for name in ["coverage.csv", "coverage.json", "pairs.csv.gz"] if good else []:
        if (OUT / name).is_file():
            brief.append((OUT.name + "/report/" + name, (OUT / name).read_bytes()))
    for p in folder.glob("*.csv.gz"):
        brief.append((OUT.name + "/report/" + p.name, p.read_bytes()))

    def scenes():
        for (p, a, s), d in dirs.items():
            for t in trials(a, p):
                f = d / (t + ".csv.gz")
                yield str(f.relative_to(R)), f.read_bytes()

    stem = "R28"
    meta["details"] = archives(folder, stem + "-scenes", scenes())
    dump(folder / "bundle.json", meta)
    brief.append((OUT.name + "/report/bundle.json", (folder / "bundle.json").read_bytes()))
    meta["reports"] = archives(folder, stem + "-report", brief)
    for item in meta["reports"] + meta["details"]:
        with zipfile.ZipFile(folder / item["name"]) as z:
            assert z.testzip() is None
    dump(OUT / "latest.json", dict(meta, folder=str(folder)))
    print("upload", folder, "complete", len(dirs), "missing", missing, "support", meta["support"])
    return not meta["partial"]


def main(cmd):
    if cmd == "plan":
        print("home", HOME, "GPU", gpuids(), "per GPU", os.getenv("JOBS", "2"), "arms", ARMS)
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
        if cmd == "coverage":
            from tf28.coverage import run

            run()
            return True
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
            if not all(complete(*job) for job in jobs(["val"])):
                raise RuntimeError("Finish val with resume first")
            dump(OUT / "replication.json", dict(arms=REPLICATE, code=code(28)))
        ok = work(["val"], False) if cmd != "replicate" else True
        if ok and (cmd == "replicate" or replication_requested()):
            ok = work(SPLITS[1:], False)
        return pack() and ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
