"""Run scripts/train_sft.py on Colab so that a lost session costs minutes, not the run (log 029).

Training writes to the fast local disk. A background thread copies every finished checkpoint to Google Drive and writes a
marker with the file sizes last, so a half-copied checkpoint is never used. Started again in a new session, it fetches the
newest complete checkpoint and continues; train_sft.py refuses to continue if data, settings or library versions differ.
If training crashes after making progress, it is continued once, with gradient checkpointing for every batch.

  python scripts/colab_train.py --drive /content/drive/MyDrive/sezgi_v02/egitim --local /content/run -- --data data --lora-r 16 ...
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

MARK = "TAMAM.json"
KEEP_EVERY = 600  # these checkpoints stay on Drive for good: a way back if a run goes bad later
SMALL = ("run_config.json", "summary.json", "trace_rank0.jsonl", "train.log")


def step_of(p: Path) -> int:
    return int(p.name.split("-")[1])


def checkpoints(d: Path) -> list[Path]:
    return sorted((p for p in d.glob("checkpoint-*") if p.name.split("-")[1].isdigit()), key=step_of)


def sizes(d: Path) -> dict[str, int]:
    return {p.relative_to(d).as_posix(): p.stat().st_size for p in d.rglob("*") if p.is_file() and p.name != MARK}


def intact(d: Path) -> bool:
    """Copied completely: the marker exists and every file has the recorded size."""
    try:
        return json.loads((d / MARK).read_text()) == sizes(d)
    except (OSError, ValueError):
        return False


def finished_locally(d: Path, quiet: float) -> bool:
    """The tool-token rows are written last; `quiet` seconds without a change make sure they are complete."""
    if not all((d / f).exists() for f in ("trainer_state.json", "tool_tokens.safetensors")):
        return False
    return time.time() - max(p.stat().st_mtime for p in d.rglob("*")) > quiet


def put(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    (dst / MARK).write_text(json.dumps(sizes(src)))


def sync(local: Path, drive: Path, quiet: float = 10) -> None:
    for f in SMALL:
        if (local / f).exists():
            shutil.copyfile(local / f, drive / f)
    ready = [c for c in checkpoints(local) if finished_locally(c, quiet)]
    if ready and not intact(drive / ready[-1].name):
        put(ready[-1], drive / ready[-1].name)
        print(f"[kayıt] {ready[-1].name} Drive'a yazıldı", flush=True)
    good = [c for c in checkpoints(drive) if intact(c)]
    for c in checkpoints(drive):
        if c in good and step_of(c) % KEEP_EVERY == 0:
            continue
        if good and step_of(c) < step_of(good[-1]) and c not in good[-2:]:  # keep the newest two complete ones
            shutil.rmtree(c, ignore_errors=True)


def insist(f, *args, tries: int = 20, wait: float = 60, **kw) -> None:
    """Repeat a copy to Drive until it works; the end result must not be lost to one Drive error."""
    for n in range(tries):
        try:
            return f(*args, **kw)
        except OSError as e:
            print(f"[kayıt] Drive hatası ({n + 1}/{tries}), tekrar denenecek:", e, flush=True)
            time.sleep(wait)
    sys.exit("Drive'a yazılamadı; sonuç Colab makinesinde duruyor, oturumu kapatma")


def restore(local: Path, drive: Path) -> Path | None:
    """Bring the newest complete checkpoint to the local disk; None means there is nothing to continue from."""
    good = [c for c in checkpoints(drive) if intact(c)]
    if not good:
        return None
    if local.exists():
        shutil.rmtree(local)
    local.mkdir(parents=True)
    for f in SMALL:
        if (drive / f).exists():
            shutil.copyfile(drive / f, local / f)
    shutil.copytree(good[-1], local / good[-1].name, ignore=shutil.ignore_patterns(MARK))
    return local / good[-1].name


def run(cmd: list[str], local: Path, drive: Path, every: float) -> int:
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(every):
            try:
                sync(local, drive)
            except OSError as e:  # Drive hiccup: training goes on, the next round tries again
                print("[kayıt] Drive hatası, tekrar denenecek:", e, flush=True)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    with (local / "train.log").open("a", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
            if "%|" not in line:  # progress bars stay on the screen only
                log.write(line)
                log.flush()
        code = p.wait()
    stop.set()
    t.join()
    insist(sync, local, drive, quiet=0)
    return code


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", type=Path, required=True)
    ap.add_argument("--local", type=Path, required=True)
    ap.add_argument("--every", type=float, default=30)
    ap.add_argument("--script", default=str(Path(__file__).with_name("train_sft.py")))
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="-- and the options of train_sft.py")
    a = ap.parse_args()
    rest = [x for x in a.rest if x != "--"]
    if intact(a.drive / "adapter"):
        print("BU EĞİTİM ZATEN BİTMİŞ:", a.drive / "adapter")
        return
    a.drive.mkdir(parents=True, exist_ok=True)
    last = restore(a.local, a.drive)
    print(f"{last.name} kaydından devam" if last else "baştan başlıyor", flush=True)
    if not last:
        shutil.rmtree(a.local, ignore_errors=True)
        a.local.mkdir(parents=True)
    cmd = [sys.executable, "-u", a.script, "--out", str(a.local), *rest]
    code = run(cmd + (["--resume"] if last else []), a.local, a.drive, a.every)
    if code:
        now = checkpoints(a.local)
        new = now and finished_locally(now[-1], 0) and (not last or step_of(now[-1]) > step_of(last))
        if not new:
            sys.exit(f"eğitim hata verdi (kod {code})")
        print(f"HATA (kod {code}); {now[-1].name} kaydından bir kez devam ediliyor", flush=True)
        code = run([*cmd, "--resume", "--no-ckpt-below", "0"], a.local, a.drive, a.every)
        if code:
            sys.exit(f"eğitim yine hata verdi (kod {code}); Drive'daki kayıttan sürdürülebilir")
    s = json.loads((a.local / "summary.json").read_text(encoding="utf-8"))
    if s["steps"] < s["planned_steps"]:
        print(f"DURAKLADI: adım {s['steps']} / {s['planned_steps']}; aynı hücreyle devam eder")
        return
    insist(put, a.local / "adapter", a.drive / "adapter")
    print("BİTTİ: adım", s["steps"], "| doğrulama kaybı", round(s["eval"]["eval_loss"], 4), "|", s["tokens_per_sec"], "token/sn |", s["train_hours"], "saat")


if __name__ == "__main__":
    main()
