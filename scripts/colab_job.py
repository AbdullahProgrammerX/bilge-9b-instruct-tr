"""Everything a v0.2 Colab notebook does, as one job for scripts/colab_bg.py (log 029). Every step can be repeated safely.

rank   LoRA r=16 against r=64, 200 steps each, on any GPU with bf16 and 22 GB or more. The speed is measured first and the
       fastest setting is used for both; the second run is stopped at step 100 and resumed from Drive.
main   the whole v0.2 run, continued after a lost session. One setting for every GPU with 40 GB or more (log 033), so that a run
       can go on with another GPU type; only the checkpointing limit is measured per GPU, and it does not change the gradients.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PIP = "transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 bitsandbytes==0.51.0"  # as in kaggle_job.py
REVISION = "80a1afcddd45b33cebad7924d3233316d33dde88"
SHORT = "--max-train 6200 --max-steps 200 --save-steps 50 --eval-steps 100 --max-val 400"
WHOLE = "--epochs 1 --save-steps 150 --eval-steps 400 --max-val 400 --time-budget-hours 20"
MAIN = "--base full --batch 2"  # unquantized; on 80 GB only 2 % slower than batch 4 (log 028)
MAIN_GB = 38


def sh(*cmd: str) -> None:
    subprocess.run(cmd, check=True)


def py(*args: str) -> None:
    sh(sys.executable, "-u", *args)


def gpu() -> tuple[str, float]:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True)
    name, mem = out.strip().splitlines()[0].split(", ")
    return name.replace(" ", "_"), int(mem) / 1024


def prepare(out: Path, archive: str, sha: dict[str, str]) -> str:
    sh("pip", "install", "-q", "-U", *PIP.split())
    free = shutil.disk_usage(out).free / 1e9
    print(f"Drive boş alan {free:.0f} GB", flush=True)
    if free < 15:
        sys.exit("Drive dolu, yer aç")
    if not (out / archive).exists():
        sys.exit(f"{archive} Drive/sezgi_v02 içinde yok")
    zipfile.ZipFile(out / archive).extractall("data")
    for f, h in sha.items():
        if hashlib.sha256(Path("data", f).read_bytes()).hexdigest() != h:
            sys.exit(f"{f} bozuk veya eski, {archive} dosyasını yeniden yükle")
    print("veri tamam", flush=True)
    code = ("from huggingface_hub import snapshot_download as d; print(d('BILGEM-AI/Bilge-9B-base', revision='%s', "
            "allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.jinja']))" % REVISION)
    model = subprocess.run([sys.executable, "-c", code], check=True, stdout=subprocess.PIPE, text=True).stdout.strip().splitlines()[-1]
    print("model tamam", flush=True)
    return model


def fastest(out: Path, name: str, tries: str, model: str) -> dict:
    """Measured once per GPU type, with the larger rank, because it needs the most memory."""
    speed = out / f"hiz_{name}.json"
    if not speed.exists():
        py("scripts/bench_config.py", "--model", model, *tries.split(), "--k", "8", "--lora-r", "64", "--out", "hiz.json")
        shutil.copyfile("hiz.json", speed)
    best = min(json.loads(speed.read_text())["results"], key=lambda r: r["hours"])
    print("SEÇİLEN AYAR:", name, "|", best["base"], "| grup", best["batch"], "| sınır", best["no_ckpt_below"], "|",
          best["tokens_per_sec"], "token/sn | ana eğitim", best["hours"], "saat", flush=True)
    return best


def train(drive: Path, model: str, s: dict, optim: str, r: int, extra: str) -> None:
    py("scripts/colab_train.py", "--drive", str(drive), "--local", f"run_{drive.name}", "--no-ckpt-below", str(s["no_ckpt_below"]),
       "--", "--model", model, "--data", "data",
       "--batch", str(s["batch"]), "--grad-accum", str(32 // s["batch"]), "--precision", "bf16", "--base", s["base"],
       "--optim", optim,
       "--lora-r", str(r), "--lora-alpha", str(2 * r), *extra.split())


def after(d: Path, model: str) -> None:
    """Measurements and report, only once the adapter is safe on Drive. An error here is printed and never touches the training result.
    Repeated after a lost session, finished items are skipped."""
    res, adapter = d / "olcum", str(d / "adapter")
    jobs = [["scripts/report_run.py", "--run", str(d), "--pack", "eval_data"]]
    if (d / "adapter/TAMAM.json").exists():
        jobs = [["scripts/measure_val.py", "--model", model, "--adapter", adapter, "--data", "data", "--out", str(res)],
                ["scripts/evaluate.py", "--model", model, "--adapter", adapter, "--tag", "sezgi-v02", "--data", "eval_data", "--out", str(res / "sonuc"),
                 "--tasks", "arc", "hellaswag", "piqa", "gsm8k", "tooltr", "--limit", "gsm8k=400"]] + jobs
    for j in jobs:
        print("\nÖLÇÜM:", j[0], flush=True)
        try:
            subprocess.run([sys.executable, "-u", *j], check=True, timeout=2 * 3600)
        except (subprocess.SubprocessError, OSError) as e:
            print("ÖLÇÜM HATASI, eğitim sonucu bundan etkilenmez:", e, flush=True)


def show(d: Path) -> None:
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    print(f"\n### {d.name} | adım {s['steps']} / {s['planned_steps']} | doğrulama kaybı {s['eval']['eval_loss']:.4f} | "
          f"{s['tokens_per_sec']} token/sn | {s['max_gpu_mem_gb']} GB | {s['train_hours']} saat")
    for x in s["samples"]:
        print("\n>", x["prompt"], "\n", x["output"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=["rank", "main"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--r", type=int, default=64)
    a = ap.parse_args()
    os.environ["USE_HUB_KERNELS"] = "0"
    name, mem = gpu()
    print(f"KART: {name}, {mem:.0f} GB", flush=True)
    if mem < (MAIN_GB if a.plan == "main" else 20):
        sys.exit("bu kart bu iş için küçük")
    model = prepare(a.out, a.zip, json.loads(a.sha))
    if a.plan == "main":
        train(a.out / "v02", model, fastest(a.out, f"ana_{name}", MAIN, model), "adamw_torch_fused", a.r, WHOLE)
        show(a.out / "v02")
        return after(a.out / "v02", model)
    tries, optim = ("--base 4bit full --batch 4 8", "adamw_torch_fused") if mem > 75 else ("--base 4bit --batch 1 2 4", "paged_adamw_8bit")
    best, d = fastest(a.out, name, tries, model), a.out / f"ayar_{name}"  # one folder per GPU type: a run never changes its GPU type
    train(d / "r16", model, best, optim, 16, SHORT)
    train(d / "r64", model, best, optim, 64, SHORT + " --stop-at-step 100")  # a planned interruption, then the resume path
    shutil.rmtree("run_r64", ignore_errors=True)
    train(d / "r64", model, best, optim, 64, SHORT)
    show(d / "r16")
    show(d / "r64")


if __name__ == "__main__":
    main()
