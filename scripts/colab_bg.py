"""Run a job on the Colab machine independently of the browser, and show its output (log 029).

Colab queues the cells of "run all" in the browser: when the internet connection drops, the running cell goes on but the next
one is never started. Therefore one cell starts the whole job as its own process and only follows its log. Run again after a
lost connection, the cell finds the running job and follows it; it never starts a second one.

  python scripts/colab_bg.py --dir /content/is --grace 600 -- python scripts/colab_job.py ...
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def lock(d: Path):
    """The open lock file, or None while a job is running. The kernel frees the lock when the job ends, however it ends."""
    f = (d / "lock").open("a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()
        return None


def supervise(d: Path, fd: int, grace: float, copy: str, cmd: list[str]) -> None:
    """Detached process: runs the job, notes the result, and gives the machine back if nobody is there to do it."""
    with (d / "log").open("ab") as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if copy:
        try:
            shutil.copyfile(d / "log", copy)
        except OSError:
            pass
    (d / "code").write_text(str(code))
    os.close(fd)
    time.sleep(grace)  # time for Drive to upload, and for the user to start the job again after an error
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    if lock(d) and addr:  # no new job has started
        urllib.request.urlopen(urllib.request.Request(f"http://{addr}/unassign", method="POST"))


def follow(d: Path, every: float = 1) -> int:
    """Print the log until the job has ended; of progress bars only one line a minute."""
    bar = 0.0
    with (d / "log").open(encoding="utf-8", errors="replace") as f:  # \r counts as a line end
        while True:
            ended = (d / "code").exists()
            free = lock(d)
            if free:
                free.close()
            part = ""
            for line in f:
                if not line.endswith("\n"):
                    part = line
                    continue
                if "%|" in line:
                    if time.time() - bar < 60:
                        continue
                    bar = time.time()
                print(line, end="", flush=True)
            if part:
                print(part, flush=True)
            if ended or free:
                return int((d / "code").read_text()) if (d / "code").exists() else 1
            time.sleep(every)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--grace", type=float, default=600)
    ap.add_argument("--copy", default="", help="copy the log here when the job ends")
    ap.add_argument("--fd", type=int, help=argparse.SUPPRESS)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if a.fd is not None:
        return supervise(a.dir, a.fd, a.grace, a.copy, cmd)
    a.dir.mkdir(parents=True, exist_ok=True)
    held = lock(a.dir)
    if held:
        (a.dir / "code").unlink(missing_ok=True)
        (a.dir / "log").write_bytes(b"")
        subprocess.Popen([sys.executable, __file__, "--dir", str(a.dir), "--grace", str(a.grace), "--copy", a.copy, "--fd", str(held.fileno()), "--", *cmd],
                         pass_fds=[held.fileno()], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        held.close()
        print("İŞ BAŞLADI. Bundan sonra internet kesilse de Colab makinesinde sürer.", flush=True)
    else:
        print("İŞ ZATEN ÇALIŞIYOR, baştan beri yazdıkları aşağıda:", flush=True)
    code = follow(a.dir)
    print("İŞ BİTTİ" if code == 0 else f"İŞ HATAYLA DURDU (kod {code})", flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
