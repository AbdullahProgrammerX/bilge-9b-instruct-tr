"""Write the v0.2 training notebooks for Colab (A100 80 GB or G4) and the data file they read from the user's Drive (log 029).

outputs/colab/sezgi_v02_veri.zip   training and validation data; upload once to Drive/sezgi_v02
outputs/colab/3_ayar_kesintisiz.ipynb   LoRA r=16 against r=64, two short runs, on whatever GPU Colab gives (G4, A100, L4): it measures the
                                   speed first and uses the fastest setting; the second run is stopped and resumed
outputs/colab/4_egitim.ipynb       the whole run; started again after a lost session, it continues

  python scripts/make_colab_train.py --data data/v02g_train --r 64
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import zipfile
from pathlib import Path

from colab_job import PIP as COLAB_PIP
from make_colab_bench import PIP, SETUP, STOP
from make_colab_bundle import ROOT, code_cell

FILES = ["bilgetr/__init__.py", "bilgetr/chat_format.py", "bilgetr/tool_tokens.py", "scripts/train_sft.py", "scripts/colab_train.py",
         "scripts/colab_bg.py", "scripts/colab_job.py"]
ZIP = "sezgi_v02_veri.zip"
STEPS = """1. `{zip}` dosyası Drive'da `sezgi_v02` klasöründe olmalı (bir kez yüklenir).
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → {gpu}** seç.
3. Soldaki **anahtar simgesi**: `HF_TOKEN` için not defteri erişimini aç.
4. **Çalışma zamanı → Tümünü çalıştır**, Drive iznini onayla. **Sekme ve bilgisayar açık kalsın.**

{note}"""
# The rank comparison runs on any GPU with bf16 and 22 GB or more, the main run needs more than 75 GB. Anything else is given back at once, so it costs nothing.
ANY_GPU = """import subprocess
name, mem = subprocess.check_output('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits', shell=True, text=True).strip().split('\\n')[0].split(', ')
GPU, MEM = name.replace(' ', '_'), int(mem) / 1024
print(f'KART: {name}, {MEM:.0f} GB')
if MEM < MIN_GB:
    print('Bu kart küçük. Oturum kapatılıyor, birim harcamasın. Daha sonra yeniden dene.')
    from google.colab import runtime
    runtime.unassign()
    raise SystemExit"""
# One cell for the whole job, so that a lost internet connection cannot leave the next step unstarted (scripts/colab_bg.py).
# The output goes through a pipe and print: a notebook cell does not show what a child process writes by itself.
JOB = """import sys
p = subprocess.Popen([sys.executable, '-u', 'scripts/colab_bg.py', '--dir', '/content/is', '--copy', f'{{OUT}}/is_{plan}.log', '--',
                        sys.executable, '-u', 'scripts/colab_job.py', '{plan}', '--out', OUT, '--zip', '{zip}', '--r', '{r}',
                        '--sha', '{sha}'],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
for line in p.stdout:
    print(line, end='', flush=True)
code = p.wait()
assert code == 0, 'Is hatayla durdu: son satirlari gonder. Oturum 10 dakika sonra kendini kapatir.'"""


def write(name: str, title: str, note: str, cells: list[dict], gpu: str = "A100 GPU (verilmezse G4)", files: list[str] = FILES, min_gb: int = 75) -> None:
    nb = [{"cell_type": "markdown", "metadata": {}, "source": f"# {title}\n\n" + STEPS.format(zip=ZIP, note=note, gpu=gpu)}, code_cell(ANY_GPU.replace("MIN_GB", str(min_gb))), code_cell(SETUP)]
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
    ap.add_argument("--r", type=int, default=64, help="LoRA rank of the main run (log 031)")
    a = ap.parse_args()
    assert COLAB_PIP in PIP, "library versions differ from the other notebooks"
    sha = {f: hashlib.sha256((a.data / f).read_bytes()).hexdigest() for f in ("train.jsonl", "val.jsonl")}
    z = ROOT / "outputs/colab" / ZIP
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as f:
        for n in sha:
            f.write(a.data / n, n)
    print(z, f"{z.stat().st_size / 1e6:.0f} MB")
    job = lambda plan: code_cell(JOB.format(plan=plan, zip=ZIP, r=a.r, sha=json.dumps(sha)))  # noqa: E731
    again = ("**İnternet kesilirse** iş Colab makinesinde sürer. Bağlantı gelince, hiçbir hücre çalışmıyorsa yeniden \"Tümünü çalıştır\" de: "
             "çalışan işi bulur ve izler, ikinci kez başlatmaz. Oturum kapanmışsa Drive'daki son kayıttan devam eder. Bitince çalışma zamanı kendini kapatır.")
    write("3_ayar_kesintisiz.ipynb", "Sezgi 3: ayar denemesi (G4, A100 veya L4)",
          "Kartı kendisi tanır, hızını ölçer ve ayarı seçer. Küçük kart (T4) gelirse oturumu kapatır. " + again, [job("rank")],
          gpu="G4 GPU (verilmezse A100 veya L4)", files=FILES + ["scripts/bench_config.py", "scripts/bench_lengths.json"], min_gb=20)
    write("4_egitim.ipynb", "Sezgi 4: v0.2 ana eğitimi", "80 GB A100 ya da G4 gerekir; daha küçük kart gelirse oturum hemen kapanır, yeniden dene. Yaklaşık 8–9 saat sürer. " + again, [job("main")])


if __name__ == "__main__":
    main()
