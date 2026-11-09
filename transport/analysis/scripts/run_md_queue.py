#!/usr/bin/env python3

from pathlib import Path
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

REPO_ROOT = Path(
    os.environ.get(
        "NASICON_PIPELINE_ROOT",
        str(Path(__file__).resolve().parents[3]),
    )
).resolve()

WORK = Path(
    os.environ.get(
        "NASICON_TRANSPORT_ROOT",
        str(REPO_ROOT / "transport" / "results" / "replicate_jobs"),
    )
).resolve()

RUNNER = REPO_ROOT / "transport" / "analysis" / "scripts" / "run_md_replicates.py"
PYTHON = Path(
    os.environ.get(
        "NASICON_PYTHON",
        sys.executable,
    )
).resolve()

MAX_CONCURRENT = 4
SEEDS = [20260811, 20260812]
TEMPERATURES = [600, 800, 1000]

# Priority:
# F2 first, then F3 so mechanism-analysis data become available early,
# followed by F1, F5, and F4.
CANDIDATES = [
    ("F2", "NASICON_C_93B191BDB2A419C1", "ORD04"),
    ("F3", "NASICON_C_0D327B5C3BFCCC7A", "ORD10"),
    ("F1", "NASICON_C_610ACBF0099065DB", "ORD04"),
    ("F5", "NASICON_C_6AB9B2633213D5F3", "ORD09"),
    ("F4", "NASICON_C_C7DFF1D7F26CAF3D", "ORD09"),
]

QUEUE_LOG = WORK / "md_queue.log"
STATE_FILE = WORK / "md_queue_state.json"
LOG_DIR = WORK / "queue_logs"
MARK_DIR = WORK / "queue_marks"

LOG_DIR.mkdir(parents=True, exist_ok=True)
MARK_DIR.mkdir(parents=True, exist_ok=True)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def log(msg):
    line = f"{stamp()} | {msg}"
    print(line, flush=True)
    with QUEUE_LOG.open("a") as f:
        f.write(line + "\n")


def jobs():
    result = []

    for label, cid, ordering in CANDIDATES:
        for temp in TEMPERATURES:
            for seed in SEEDS:
                output_root = f"runs/{label}_{temp}K_seed{seed}"
                run_dir = (
                    WORK
                    / output_root
                    / f"{cid}_{ordering}_{temp}K"
                )

                result.append(
                    {
                        "label": label,
                        "cid": cid,
                        "ordering": ordering,
                        "temp": temp,
                        "seed": seed,
                        "output_root": output_root,
                        "run_dir": run_dir,
                    }
                )

    return result


ALL_JOBS = jobs()


def active_runner_processes():
    active = {}

    proc = Path("/proc")

    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue

        try:
            raw = (entry / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue

        if not raw:
            continue

        args = [
            x.decode(errors="replace")
            for x in raw.split(b"\0")
            if x
        ]

        if str(RUNNER) not in args:
            continue

        try:
            idx = args.index("--output-root")
            output_root = args[idx + 1]
        except (ValueError, IndexError):
            continue

        active[output_root] = int(entry.name)

    return active


def marker(job):
    return MARK_DIR / (
        f"{job['label']}_{job['temp']}K_seed{job['seed']}.launched"
    )


def status(job, active):
    run_dir = job["run_dir"]

    if (run_dir / "COMPLETE.json").exists():
        return "COMPLETE"

    if (run_dir / "FAILED.json").exists():
        return "FAILED"

    if job["output_root"] in active:
        return "RUNNING"

    if marker(job).exists():
        return "STALLED_NEEDS_REVIEW"

    return "PENDING"


def save_state(active):
    counts = {
        "COMPLETE": 0,
        "RUNNING": 0,
        "PENDING": 0,
        "FAILED": 0,
        "STALLED_NEEDS_REVIEW": 0,
    }

    records = []

    for job in ALL_JOBS:
        s = status(job, active)
        counts[s] += 1

        records.append(
            {
                "label": job["label"],
                "candidate_id": job["cid"],
                "ordering_id": job["ordering"],
                "temperature_K": job["temp"],
                "seed": job["seed"],
                "status": s,
                "output_root": job["output_root"],
            }
        )

    STATE_FILE.write_text(
        json.dumps(
            {
                "updated_utc": stamp(),
                "max_concurrent": MAX_CONCURRENT,
                "counts": counts,
                "jobs": records,
            },
            indent=2,
        )
        + "\n"
    )

    return counts


def launch(job):
    log_path = LOG_DIR / (
        f"{job['label']}_{job['temp']}K_seed{job['seed']}.out"
    )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        str(PYTHON),
        str(RUNNER),
        "--temperatures",
        str(job["temp"]),
        "--candidate-ids",
        job["cid"],
        "--output-root",
        job["output_root"],
        "--starting-temperature",
        "300",
        "--equil-ps",
        "5",
        "--production-ps",
        "20",
        "--seed",
        str(job["seed"]),
    ]

    marker(job).write_text(
        json.dumps(
            {
                "launched_utc": stamp(),
                "command": cmd,
            },
            indent=2,
        )
        + "\n"
    )

    fh = log_path.open("ab", buffering=0)

    p = subprocess.Popen(
        cmd,
        stdout=fh,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
        cwd=str(WORK),
    )

    log(
        f"LAUNCHED pid={p.pid} "
        f"{job['label']} {job['temp']}K seed={job['seed']}"
    )


log("QUEUE_SUPERVISOR_START")
log(f"MAX_CONCURRENT={MAX_CONCURRENT}")
log(f"TOTAL_TARGET_RUNS={len(ALL_JOBS)}")

while True:
    active = active_runner_processes()

    # Mark already-running manual jobs so they are never accidentally
    # relaunched if they later disappear without COMPLETE/FAILED.
    for job in ALL_JOBS:
        if job["output_root"] in active and not marker(job).exists():
            marker(job).write_text(
                json.dumps(
                    {
                        "observed_running_utc": stamp(),
                        "pid": active[job["output_root"]],
                        "origin": "preexisting_manual_run",
                    },
                    indent=2,
                )
                + "\n"
            )

    counts = save_state(active)

    if counts["COMPLETE"] == len(ALL_JOBS):
        log("ALL_30_RUNS_COMPLETE")
        break

    slots = max(0, MAX_CONCURRENT - len(active))

    if slots:
        for job in ALL_JOBS:
            if slots <= 0:
                break

            if status(job, active) != "PENDING":
                continue

            launch(job)
            slots -= 1

        time.sleep(5)

    time.sleep(25)
