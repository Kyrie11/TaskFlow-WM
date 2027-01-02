"""Reuse intact checkpoints. Never repair a failed signature by overwriting a job."""

import fcntl
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from scripts import flow30 as old
from tf30.config import OUT, SEEDS, code, digest, dump, read, signature, trials
from tf31.router import paired
from tf31.run import ROOT, done, summary
from tf31.value import selection


def audit():
    errors = []
    hold = None
    for p, a, s in old.jobs(["val"]):
        d = OUT / p / f"{a}_{s}"
        try:
            m = read(d / "done.json")
            if (m["phase"], m["arm"], m["seed"], m["smoke"]) != (p, a, s, False):
                raise ValueError("identity/smoke")
            if m["code"] != code(30):
                raise ValueError("code hash changed")
            if len(set(m["monitor_keys"])) != 92:
                raise ValueError("selection keys")
            if hold is None:
                hold = set(m["monitor_keys"])
            if set(m["monitor_keys"]) != hold:
                raise ValueError("inconsistent holdout")
            if m["signature"] != signature(a, s, p):
                raise ValueError(
                    f"training provenance mismatch. Check source checkpoint, data, index and BATCH/EVAL_BATCH (recorded {m['batch']}/{m['eval_batch']})"
                )
            if set(m["files"]) != {t + ".csv.gz" for t in trials(a, p)} | {"head.pt"}:
                raise ValueError("file manifest")
            for name, sha in m["files"].items():
                if digest(d / name) != sha:
                    raise ValueError("checksum " + name)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            errors.append([d.name, str(exc)])
    dump(ROOT / "audit.json", {"fingerprint": code(30), "errors": errors})
    print("validation audit", 27 - len(errors), "/ 27", errors, flush=True)
    return not errors


def probe():
    gpus = old.gpuids()

    def run(gpu, seeds):
        ok = True
        for seed in seeds:
            if done(seed):
                continue
            log = ROOT / f"probe_{seed}.log"
            print("probe", gpu, seed, log, flush=True)
            with log.open("w") as stream:
                r = subprocess.run(
                    [sys.executable, "-u", "-m", "tf31.run", str(seed)],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    check=False,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            print(old.log_tail(log), flush=True)
            ok = ok and r.returncode == 0 and done(seed)
        return ok

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        results = list(
            pool.map(run, gpus, [SEEDS[j :: len(gpus)] for j in range(len(gpus))])
        )
    return all(results)


def pack():
    # Build a standalone probe report even on an interrupted or failed run.
    target = ROOT / ("upload_" + str(time.time_ns()))
    target.mkdir()
    reports = []
    missing = []
    for seed in SEEDS:
        if done(seed):
            reports.append(ROOT / str(seed))
        else:
            missing.append(seed)
    files = [p for p in [ROOT / "audit.json", *ROOT.glob("probe_*.log")] if p.is_file()]
    files.extend(
        d / name
        for d in reports
        for name in ("done.json", "scores.csv.gz", "selector.csv.gz")
    )
    error = None
    with zipfile.ZipFile(target / "R31-probe.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.suffix == ".log":
                z.writestr(f.name, old.log_tail(f))
            else:
                z.write(f, str(f.relative_to(ROOT)))
        if not missing:
            try:
                tables = [
                    pd.read_csv(d / "scores.csv.gz", dtype={"key": str})
                    for d in reports
                ]
                routed = paired(
                    [
                        pd.read_csv(
                            d / "selector.csv.gz", dtype={"key": str}
                        ).set_index("key")
                        for d in reports
                    ]
                )
                z.writestr("selector.csv", routed.to_csv(index=False))
                z.writestr("summary.csv", summary(tables).to_csv(index=False))
                z.writestr("value.csv", selection(tables).to_csv(index=False))
            except (
                OSError,
                KeyError,
                TypeError,
                ValueError,
                RuntimeError,
                AssertionError,
            ):
                error = traceback.format_exc()
                print(error)
        import json

        z.writestr(
            "manifest.json",
            json.dumps(
                {"code": code(31), "missing": missing, "error": error}, indent=2
            ),
        )
    info = {
        "folder": str(target),
        "missing": missing,
        "summary_error": error,
        "replication": False,
    }
    try:
        # Include the latest valid matched bundle, with explicit split status.
        prev = read(OUT / "latest.json")
        if prev.get("code") != code(30):
            raise ValueError("incompatible legacy bundle")
        src = Path(prev["folder"])
        if not src.is_dir():
            src = OUT / src.name
        if src.resolve().parent != OUT.resolve() or not src.name.startswith("upload_"):
            raise ValueError("unexpected bundle folder")
        for record in prev["reports"] + prev["details"]:
            name = record["name"]
            if (
                Path(name).name != name
                or not name.endswith(".zip")
                or digest(src / name) != record["sha256"]
            ):
                raise ValueError(name)
            shutil.copyfile(src / name, target / name)
        info["old_jobs"] = prev["complete"]
        info["replication"] = (
            prev["complete"] == 81
            and not prev["partial"]
            and all(old.complete(*job) for job in old.jobs(old.SPLITS))
        )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        info["old_bundle_error"] = str(exc)
    info["sha256"] = {f.name: digest(f) for f in target.glob("*.zip")}
    for f in target.glob("*.zip"):
        with zipfile.ZipFile(f) as z:
            if z.testzip():
                raise ValueError("bad ZIP " + f.name)
    dump(ROOT / "latest.json", info)
    dump(target / "upload.json", info)
    print(
        "Upload files in",
        target,
        "missing probe seeds",
        missing,
        "replicated",
        info["replication"],
        info.get("old_bundle_error", ""),
    )
    return not missing and not error


def main(cmd):
    if cmd == "plan":
        print(
            "audit -> probe (3 seeds, one worker/GPU) -> optional replicate (54 jobs, cached) -> pack"
        )
        return old.main("plan")
    if cmd not in ("audit", "probe", "replicate", "pack", "all"):
        raise ValueError(cmd)
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "lock").open("a") as l:
        fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if cmd == "pack":
            return pack()
        if not audit():
            return False
        if cmd == "audit":
            return True
        primary = secondary = True
        if cmd in ("probe", "all"):
            primary = probe()
        if cmd in ("replicate", "all"):
            secondary = (
                subprocess.run(
                    ["bash", "scripts/start30.sh", "replicate"], check=False
                ).returncode
                == 0
            )
        packed = pack()
        return (
            primary
            and secondary
            and (packed if cmd != "replicate" else True)
            and (cmd == "probe" or read(ROOT / "latest.json")["replication"])
        )


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
