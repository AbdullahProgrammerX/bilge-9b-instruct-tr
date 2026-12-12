"""Run Kaggle jobs one after another: push, wait until the kernel completes, push the next one.

Network errors while polling are retried; the chain stops if a job fails. With --attached the first job is already running.
If this process dies, start it again with the remaining jobs.

  python scripts/kaggle_chain.py resume_a resume_b
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from kaggle_job import BUSY, JOBS, USER


def status(slug: str) -> str:
    p = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{slug}"], capture_output=True, text=True)
    out = (p.stdout + p.stderr).lower()
    return next((s for s in ("complete", "error", "cancel", "running", "queued") if p.returncode == 0 and s in out), "unknown")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", choices=list(JOBS))
    ap.add_argument("--attached", action="store_true", help="the first job is already running: only wait for it")
    ap.add_argument("--poll", type=int, default=120, help="seconds between status checks")
    a = ap.parse_args()
    for i, name in enumerate(a.jobs):
        if i or not a.attached:
            while (rc := subprocess.run([sys.executable, "scripts/kaggle_job.py", name, "--push"]).returncode) == BUSY:
                print(time.strftime("%H:%M"), name, "waits for a free GPU session", flush=True)
                time.sleep(a.poll)
            if rc:
                sys.exit(f"{name} could not be pushed; the chain stops here")
            time.sleep(60)  # a re-pushed kernel still reports the old version's status for a moment
        seen = None
        while (s := status(JOBS[name]["title"])) not in ("complete", "error", "cancel"):
            if s != seen:
                print(time.strftime("%H:%M"), name, s, flush=True)
                seen = s
            time.sleep(a.poll)
        print(time.strftime("%H:%M"), name, s, flush=True)
        if s != "complete":
            sys.exit(f"{name} ended with status {s}; the chain stops here")


if __name__ == "__main__":
    main()
