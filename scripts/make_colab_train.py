"""Write the v0.2 training notebooks for Colab (A100 80 GB or G4) and the data file they read from the user's Drive (log 029).

outputs/colab/sezgi_v02_veri.zip   training and validation data; upload once to Drive/sezgi_v02
outputs/colab/3_ayar_tum_kartlar.ipynb   LoRA r=16 against r=64, two short runs, on whatever GPU Colab gives (G4, A100, L4): it measures the
                                   speed first and uses the fastest setting; the second run is stopped and resumed
outputs/colab/4_egitim.ipynb       the whole run; started again after a lost session, it continues

  python scripts/make_colab_train.py --data data/v02g_train --r 16
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import zipfile
from pathlib import Path

from make_colab_bench import ACCESS, PIP, SETUP, STOP
from make_colab_bundle import ROOT, code_cell

FILES = ["bilgetr/__init__.py", "bilgetr/chat_format.py", "bilgetr/tool_tokens.py", "scripts/train_sft.py", "scripts/colab_train.py"]
ZIP = "sezgi_v02_veri.zip"
STEPS = """1. `{zip}` dosyası Drive'da `sezgi_v02` klasöründe olmalı (bir kez yüklenir).
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → {gpu}** seç.
3. Soldaki **anahtar simgesi**: `HF_TOKEN` için not defteri erişimini aç.
4. **Çalışma zamanı → Tümünü çalıştır**, Drive iznini onayla. **Sekme ve bilgisayar açık kalsın.**

{note}"""
CHECK = """import hashlib, shutil, zipfile
mem = int(subprocess.check_output("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits", shell=True, text=True).split()[0]) / 1024
assert mem > 75, f'Bu GPU {{mem:.0f}} GB; ayarlar 80 GB icin olculdu. A100 (80 GB) ya da G4 sec.'
free = shutil.disk_usage('/content/drive/MyDrive').free / 1e9
print(f'GPU {{mem:.0f}} GB, Drive bos alan {{free:.0f}} GB'); assert free > 15, 'Drive dolu, yer ac'
assert os.path.exists(f'{{OUT}}/{zip}'), '{zip} Drive/sezgi_v02 icinde yok'
zipfile.ZipFile(f'{{OUT}}/{zip}').extractall('data')
SHA = {sha}
for f, h in SHA.items():
    assert hashlib.sha256(open(f'data/{{f}}', 'rb').read()).hexdigest() == h, f + ' bozuk, zip dosyasini yeniden yukle'
print('veri tamam')"""
MODEL = """from huggingface_hub import snapshot_download
MODEL = snapshot_download('BILGEM-AI/Bilge-9B-base', revision='80a1afcddd45b33cebad7924d3233316d33dde88', allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.jinja'])
os.environ['USE_HUB_KERNELS'] = '0'; print(MODEL)"""
# fastest setting of log 028; effective batch 32 as in v0.1; alpha/r = 2
COMMON = ("--model {{MODEL}} --data data --batch 4 --grad-accum 8 --precision bf16 --base full --optim adamw_torch_fused "
          "--no-ckpt-below 3572 --lora-r {r} --lora-alpha {a}")
RUN = "!python scripts/colab_train.py --drive {{OUT}}/{name} --local /content/run_{name} -- " + COMMON + " {extra}"
# The rank comparison runs on any GPU with bf16 and 22 GB or more. Anything else is given back at once, so it costs nothing.
ANY_GPU = """import subprocess
name, mem = subprocess.check_output('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits', shell=True, text=True).strip().split('\\n')[0].split(', ')
GPU, MEM = name.replace(' ', '_'), int(mem) / 1024
print(f'KART: {name}, {MEM:.0f} GB')
if MEM < 20:
    print('Bu kart küçük. Oturum kapatılıyor, birim harcamasın. Daha sonra yeniden dene.')
    from google.colab import runtime
    runtime.unassign()
    raise SystemExit"""
BENCH_ANY = """import json, shutil
SPEED = f'{OUT}/hiz_{GPU}.json'  # measured once per GPU type
if not os.path.exists(SPEED):
    tries = '--base 4bit full --batch 4 8' if MEM > 75 else '--base 4bit --batch 1 2 4'
    !python scripts/bench_config.py --model {MODEL} {tries} --k 8 --lora-r 64 --out /content/hiz.json 2>&1 | grep --line-buffered -v Warning
    shutil.copyfile('/content/hiz.json', SPEED)
best = min(json.load(open(SPEED))['results'], key=lambda r: r['hours'])
BATCH, ACCUM, CKPT, BASE = best['batch'], 32 // best['batch'], best['no_ckpt_below'], best['base']
OPTIM = 'adamw_torch_fused' if MEM > 75 else 'paged_adamw_8bit'
DIR = f'{OUT}/ayar_{GPU}'; os.makedirs(DIR, exist_ok=True)  # one folder per GPU type: a run never changes its GPU type
print('SEÇİLEN AYAR:', GPU, '|', BASE, '| grup', BATCH, 'x', ACCUM, '| sınır', CKPT, '|', best['tokens_per_sec'], 'token/sn | ana eğitim', best['hours'], 'saat')"""
COMMON_ANY = ("--model {{MODEL}} --data data --batch {{BATCH}} --grad-accum {{ACCUM}} --precision bf16 --base {{BASE}} --optim {{OPTIM}} "
              "--no-ckpt-below {{CKPT}} --lora-r {r} --lora-alpha {a}")
SHOW = """import json
for n in {names}:
    f = f'{{{dir}}}/{{n}}/summary.json'
    if not os.path.exists(f): print(n, 'sonuc yok'); continue
    s = json.load(open(f))
    print('\\n###', n, '| adim', s['steps'], '/', s['planned_steps'], '| dogrulama kaybi', round(s['eval']['eval_loss'], 4), '|', s['tokens_per_sec'], 'token/sn |', s['max_gpu_mem_gb'], 'GB |', s['train_hours'], 'saat')
    for x in s['samples']: print('\\n>', x['prompt'], '\\n', x['output'])"""


def write(name: str, title: str, note: str, cells: list[dict], gpu: str = "A100 GPU (verilmezse G4)", files: list[str] = FILES,
          first: list[dict] = []) -> None:
    nb = [{"cell_type": "markdown", "metadata": {}, "source": f"# {title}\n\n" + STEPS.format(zip=ZIP, note=note, gpu=gpu)}, *first, code_cell(SETUP)]
    for f in files:
        src = (ROOT / f).read_text(encoding="utf-8")
        if f.endswith(".py"):
            ast.parse(src)
        nb.append(code_cell(f"%%writefile {f}\n{src}"))
    out = ROOT / "outputs/colab" / name
    out.write_text(json.dumps({"cells": nb + cells + [code_cell(STOP)], "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "accelerator": "GPU", "colab": {}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e3:.0f} kB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/v02g_train")
    ap.add_argument("--r", type=int, default=16, help="LoRA rank of the main run, chosen with 3_ayar_tum_kartlar.ipynb")
    a = ap.parse_args()
    sha = {f: hashlib.sha256((a.data / f).read_bytes()).hexdigest() for f in ("train.jsonl", "val.jsonl")}
    z = ROOT / "outputs/colab" / ZIP
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as f:
        for n in sha:
            f.write(a.data / n, n)
    print(z, f"{z.stat().st_size / 1e6:.0f} MB")
    start = [code_cell(PIP), code_cell(ACCESS), code_cell(CHECK.format(zip=ZIP, sha=sha)), code_cell(MODEL)]
    short = "--max-train 6200 --max-steps 200 --save-steps 50 --eval-steps 100 --max-val 400"
    run = lambda r, name, extra: code_cell(RUN.format(r=r, a=2 * r, name=name, extra=extra))  # noqa: E731
    check = "\n".join(x for x in CHECK.splitlines() if not x.startswith(("mem =", "assert mem"))).replace("GPU {{mem:.0f}} GB, ", "")
    assert "mem" not in check
    run_any = lambda r, name, extra: code_cell(  # noqa: E731
        RUN.replace(COMMON, COMMON_ANY).replace("{{OUT}}", "{{DIR}}").format(r=r, a=2 * r, name=name, extra=extra))
    for old in ("3_ayar.ipynb", "3_ayar_l4.ipynb"):
        (ROOT / "outputs/colab" / old).unlink(missing_ok=True)
    write("3_ayar_tum_kartlar.ipynb", "Sezgi 3: ayar denemesi (G4, A100 veya L4)",
          "Kartı kendisi tanır, hızını ölçer ve ayarı seçer. Küçük kart (T4) gelirse oturumu kapatır. Bitince de çalışma zamanı kendini kapatır. "
          "Bağlantı koparsa yeniden \"Tümünü çalıştır\" de; aynı tür kart gelirse kaldığı yerden sürer.",
          [code_cell(PIP), code_cell(ACCESS), code_cell(check.format(zip=ZIP, sha=sha)), code_cell(MODEL), code_cell(BENCH_ANY),
           run_any(16, "r16", short), run_any(64, "r64", short + " --stop-at-step 100"),  # a planned interruption, then the resume path
           code_cell("!rm -rf /content/run_r64"), run_any(64, "r64", short), code_cell(SHOW.format(dir="DIR", names=["r16", "r64"]))],
          gpu="G4 GPU (verilmezse A100 veya L4)", files=FILES + ["scripts/bench_config.py", "scripts/bench_lengths.json"], first=[code_cell(ANY_GPU)])
    write("4_egitim.ipynb", "Sezgi 4: v0.2 ana eğitimi",
          "Yaklaşık 8–9 saat sürer. **Bağlantı koparsa aynı not defterinde yeniden \"Tümünü çalıştır\" de**, son kayıttan devam eder. Bitince çalışma zamanı kendini kapatır.",
          start + [run(a.r, "v02", "--epochs 1 --save-steps 150 --eval-steps 400 --max-val 400 --time-budget-hours 11"), code_cell(SHOW.format(dir="OUT", names=["v02"]))])


if __name__ == "__main__":
    main()
