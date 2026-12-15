"""The preference training of v0.3 as one job for scripts/colab_bg.py (log 039). Every step can be repeated safely.

1. trial  8 steps that include the longest pairs: does it fit into the memory, and how long will the whole run take?
          If that is more than --max-hours, nothing else starts, so the compute units are not used up without a decision.
2. main   scripts/train_dpo.py; every save goes to Drive, and a new session continues from the newest complete one.

  python scripts/colab_dpo.py --out /content/drive/MyDrive/sezgi_v02 --sha '{"pairs.jsonl": ...}'
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from colab_job import MAIN_GB, PIP, REVISION, gpu, py, sh
from colab_train import MARK, insist, intact, put

ADAPTER_SHA = "d154bad72981a1cf3b65b19d1e960ee3eadbf1028267aa6a611acf33bfe625ca"  # v0.2
SMALL = ("history.json", "summary.json")
TRIAL = 128


def number(d: Path) -> int:
    return int(d.name.split("-")[1])


def states(d: Path) -> list[Path]:
    return sorted((p for p in d.glob("state-*") if p.name.split("-")[1].isdigit()), key=number)


def sync(local: Path, drive: Path) -> None:
    """train_dpo.py writes state-N last, so step-N is complete once state-N exists. On Drive the marker file comes last."""
    for s in states(local):
        missing = [n for n in (f"step-{number(s)}", s.name) if not intact(drive / n)]
        for n in missing:
            put(local / n, drive / n)
        if missing:
            print(f"[kayıt] {number(s)}. adım Drive'a yazıldı", flush=True)
    good = [s for s in states(drive) if intact(s)]
    for s in good[:-1]:
        shutil.rmtree(s, ignore_errors=True)
    for f in SMALL:
        if (local / f).exists():
            shutil.copyfile(local / f, drive / f)


def restore(local: Path, drive: Path) -> int:
    """Bring the newest complete save to the local disk; 0 means there is none."""
    good = [s for s in states(drive) if intact(s) and intact(drive / f"step-{number(s)}")]
    shutil.rmtree(local, ignore_errors=True)
    local.mkdir(parents=True)
    if not good:
        return 0
    for name in (f"step-{number(good[-1])}", good[-1].name):
        shutil.copytree(drive / name, local / name, ignore=shutil.ignore_patterns(MARK))
    return number(good[-1])


def trial_pairs(rows: list[dict], n: int, longest: int = 16) -> list[dict]:
    """The longest pairs (memory) and the first ones of the shuffled file (speed)."""
    order = sorted(range(len(rows)), key=lambda i: -size(rows[i]))[:longest]
    return [rows[i] for i in order] + [r for i, r in enumerate(rows) if i not in set(order)][:n - len(order)]


def size(r: dict) -> int:
    """Characters that the model reads for this pair: both conversations."""
    return 2 * len(json.dumps([r["messages"], r["tools"]], ensure_ascii=False)) + len(r["chosen"]) + len(r["rejected"])


def estimate(s: dict, rows: list[dict], part: list[dict], held_out: int, per_step: int, saves: int) -> float:
    """Hours of the whole run from the trial's summary, corrected for the trial's longer pairs."""
    mean = lambda x: sum(map(size, x)) / len(x)  # noqa: E731
    steps = math.ceil(len(rows) / per_step)
    return (steps * s["sec_per_step"] * mean(rows) / mean(part) + (len(rows) + held_out * (1 + saves)) / s["pairs_measured_per_sec"]) / 3600


def read(f: Path) -> list[dict]:
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]


def prepare(out: Path, data: Path, sha: dict[str, str], start: str = "v02/adapter", start_sha: str = ADAPTER_SHA) -> tuple[str, Path]:
    for f, h in sha.items():
        if hashlib.sha256((data / f).read_bytes()).hexdigest() != h:
            sys.exit(f"{f} bozuk: not defterini yeniden yükle")
    free = shutil.disk_usage(out).free / 1e9
    print(f"Drive boş alan {free:.0f} GB", flush=True)
    if free < 8:
        sys.exit("Drive'da en az 8 GB boş yer gerekli")
    src = out / start
    if not intact(src):
        sys.exit(f"başlangıç modeli Drive/sezgi_v02/{start} içinde yok ya da eksik")
    adapter = Path("v02_adapter")
    shutil.rmtree(adapter, ignore_errors=True)
    shutil.copytree(src, adapter, ignore=shutil.ignore_patterns(MARK))
    if hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest() != start_sha:
        sys.exit(f"Drive'daki {start} beklenen model değil")
    sh("pip", "install", "-q", "-U", *PIP.split())
    code = ("from huggingface_hub import snapshot_download as d; print(d('BILGEM-AI/Bilge-9B-base', revision='%s', "
            "allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.jinja']))" % REVISION)
    model = subprocess.run([sys.executable, "-c", code], check=True, stdout=subprocess.PIPE, text=True).stdout.strip().splitlines()[-1]
    print(f"veri, başlangıç modeli ({start}) ve temel model tamam", flush=True)
    return model, adapter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="the project folder on Drive")
    ap.add_argument("--sha", required=True)
    ap.add_argument("--data", type=Path, default=Path("pref"))
    ap.add_argument("--run", default="v03")
    ap.add_argument("--max-hours", type=float, default=3.5)
    ap.add_argument("--start", default="v02/adapter", help="the adapter to continue, under --out; it is also the reference")
    ap.add_argument("--start-sha", default=ADAPTER_SHA)
    a = ap.parse_args()
    os.environ["USE_HUB_KERNELS"] = "0"
    name, mem = gpu()
    print(f"KART: {name}, {mem:.0f} GB", flush=True)
    if mem < MAIN_GB:
        sys.exit("bu kart bu iş için küçük")
    drive, local = a.out / a.run, Path(f"run_{a.run}")
    if (drive / "summary.json").exists():
        return print("BU EĞİTİM ZATEN BİTMİŞ:", drive, flush=True)
    model, adapter = prepare(a.out, a.data, json.loads(a.sha), a.start, a.start_sha)
    drive.mkdir(exist_ok=True)
    common = ["scripts/train_dpo.py", "--model", model, "--adapter", str(adapter)]
    step = restore(local, drive)
    if step:
        print(f"{step}. adımdaki kayıttan devam", flush=True)
    else:
        rows, held = read(a.data / "pairs.jsonl"), read(a.data / "val_pairs.jsonl")
        part, t = trial_pairs(rows, TRIAL), Path("deneme")
        shutil.rmtree(t, ignore_errors=True)
        (t / "data").mkdir(parents=True)
        for f, x in (("pairs", part), ("val_pairs", held[:32])):
            (t / f"data/{f}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in x), encoding="utf-8")
        py(*common, "--data", str(t / "data"), "--out", str(t / "run"), "--saves", "1")
        s = json.loads((t / "run/summary.json").read_text(encoding="utf-8"))
        shutil.copyfile(t / "run/summary.json", drive / "deneme.json")
        shutil.rmtree(t / "run", ignore_errors=True)
        hours = estimate(s, rows, part, len(held), 16, 4)
        print(f"DENEME TAMAM: en çok {s['max_gpu_mem_gb']} GB bellek. Asıl eğitim yaklaşık {hours:.1f} saat sürecek "
              f"(A100 80 GB'ta yaklaşık {hours * 13.1:.0f} birim).", flush=True)
        if hours > a.max_hours:
            sys.exit(f"Bu, {a.max_hours} saatlik sınırın üstünde. Asıl eğitim BAŞLATILMADI.")
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(30):
            try:
                sync(local, drive)
            except OSError as e:
                print("[kayıt] Drive hatası, tekrar denenecek:", e, flush=True)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        py(*common, "--data", str(a.data), "--out", str(local))
    finally:
        stop.set()
        t.join()
        insist(sync, local, drive)
    print("BİTTİ. Kayıtlar Drive'da:", drive, flush=True)


if __name__ == "__main__":
    main()
