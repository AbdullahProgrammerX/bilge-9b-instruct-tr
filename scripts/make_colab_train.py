"""Write the v0.2 training notebooks for Colab (A100 or G4) and the data file they read from the user's Drive (log 029).

outputs/colab/sezgi_v02_veri.zip   training and validation data; upload once to Drive/sezgi_v02
outputs/colab/3_ayar_kesintisiz.ipynb   LoRA r=16 against r=64, two short runs, on whatever GPU Colab gives (G4, A100, L4): it measures the
                                   speed first and uses the fastest setting; the second run is stopped and resumed
outputs/colab/4_egitim.ipynb       the whole run; started again after a lost session, it continues. Then the tests and the report
outputs/colab/5_rapor.ipynb        the same report at any time, also during training, without a GPU (scripts/report_run.py)

  python scripts/make_colab_train.py --data data/v02g_train --r 64
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

from colab_job import MAIN_GB, PIP as COLAB_PIP
from make_colab_bench import PIP, SETUP, STOP
from make_colab_bundle import ROOT, code_cell

sys.path.insert(0, str(ROOT))
from bilgetr.evalsuite import load_task  # noqa: E402

FILES = ["bilgetr/__init__.py", "bilgetr/chat_format.py", "bilgetr/tool_tokens.py", "scripts/train_sft.py", "scripts/colab_train.py",
         "scripts/colab_bg.py", "scripts/colab_job.py", "scripts/bench_config.py", "scripts/bench_lengths.json"]
REPORT = ["bilgetr/__init__.py", "bilgetr/chat_format.py", "bilgetr/tooltr.py", "bilgetr/evalsuite.py", "scripts/evaluate.py", "scripts/compare_evals.py",
          "scripts/report_run.py"]
ZIP = "sezgi_v02_veri.zip"
TESTS = ("arc", "hellaswag", "piqa", "gsm8k", "tooltr")
OLD = ("bilge-base", "mert-bilge", "sezgi-v01")
STEPS = """1. `{zip}` dosyası Drive'da `sezgi_v02` klasöründe olmalı (bir kez yüklenir).
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → {gpu}** seç.
3. Soldaki **anahtar simgesi**: `HF_TOKEN` için not defteri erişimini aç.
4. **Çalışma zamanı → Tümünü çalıştır**, Drive iznini onayla. **Sekme ve bilgisayar açık kalsın.**

{note}"""
# The rank comparison runs on any GPU with bf16 and 22 GB or more, the main run needs 40 GB. Anything else is given back at once, so it costs nothing.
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

UNPACK = """import base64, io, zipfile
zipfile.ZipFile(io.BytesIO(base64.b64decode(open('paket.b64').read()))).extractall('eval_data')
print('sınav paketi tamam')"""
SHOW = """import sys
sys.path.insert(0, 'scripts')
from pathlib import Path
import report_run
report_run.show(Path(OUT) / 'v02/rapor')"""
CPU_SETUP = """import os, subprocess, sys
from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/sezgi_v02'
assert os.path.isdir(f'{OUT}/v02'), 'Eğitim henüz başlamamış: Drive/sezgi_v02/v02 yok'
for d in ('bilgetr', 'scripts'): os.makedirs(f'/content/sezgi/{d}', exist_ok=True)
%cd /content/sezgi"""


def pack() -> bytes:
    """The test questions with only the fields evalsuite.load_task reads, the older models' results without their texts, and the
    training data profile. Small enough to travel inside the notebook. Checked here: every task loads exactly as from the full files."""
    raw = ROOT / "data/raw/eval"
    cut = lambda rows, *keys: [{k: r[k] for k in keys} for r in rows]  # noqa: E731
    read = lambda f: json.loads((raw / f).read_text(encoding="utf-8"))  # noqa: E731
    lines = lambda f: [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
    arc, hs, gsm, piqa = "ARC-Challenge-TR/ARC-Challenge-TR.json", "Hellaswag-TR/HellaSwag-TR.json", "GSM8K-TR/test_translated.json", "PIQA-TR/data/validation.jsonl"
    files = {arc: cut(read(arc), "id", "choices translated", "question translated", "answerKey"), hs: cut(read(hs), "id", "choices", "answer", "question"),
             gsm: {"data": cut(read(gsm)["data"], "gold_answer", "question translated")},
             piqa: cut(lines(raw / piqa), "goal_tr", "sol1_tr", "sol2_tr", "label"),
             "veri_profili.json": json.loads((ROOT / "docs/data_v02_profile.json").read_text(encoding="utf-8"))}
    for m in OLD:
        for t in TESTS:
            rows = lines(ROOT / "docs/runs" / ("tooltr" if t == "tooltr" else "colab_main") / m / f"{t}.jsonl")
            files[f"onceki/{m}/{t}.jsonl"] = [{k: v for k, v in r.items() if k not in ("output", "letter_top1", "stopped")} for r in rows]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_LZMA) as z:
        for name, x in files.items():
            z.writestr(name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in x) if name.endswith(".jsonl") else json.dumps(x, ensure_ascii=False))
        for f in ("tools.json", "items.jsonl"):
            z.write(ROOT / "eval/tooltr" / f, f"tooltr/{f}")
    with tempfile.TemporaryDirectory() as d:
        zipfile.ZipFile(buf).extractall(d)
        for t in TESTS:
            assert load_task(t, d) == load_task(t, ROOT / "eval" if t == "tooltr" else raw), t
    return buf.getvalue()


def pack_cells() -> list[dict]:
    text = base64.b64encode(pack()).decode()
    return [code_cell("%%writefile paket.b64\n" + "\n".join(text[i:i + 20000] for i in range(0, len(text), 20000))), code_cell(UNPACK)]


def write(name: str, title: str, note: str, cells: list[dict], gpu: str = "A100 GPU (verilmezse G4)", files: list[str] = FILES, min_gb: int = MAIN_GB) -> None:
    """Without `gpu`: a notebook for a machine without a graphics card, which does not close itself."""
    if gpu:
        nb = [{"cell_type": "markdown", "metadata": {}, "source": f"# {title}\n\n" + STEPS.format(zip=ZIP, note=note, gpu=gpu)}, code_cell(ANY_GPU.replace("MIN_GB", str(min_gb))), code_cell(SETUP)]
    else:
        nb = [{"cell_type": "markdown", "metadata": {}, "source": f"# {title}\n\n{note}"}, code_cell(CPU_SETUP)]
    for f in files:
        src = (ROOT / f).read_text(encoding="utf-8")
        if f.endswith(".py"):
            ast.parse(src)
        nb.append(code_cell(f"%%writefile {f}\n{src}"))
    out = ROOT / "outputs/colab" / name
    out.write_text(json.dumps({"cells": nb + cells + ([code_cell(STOP)] if gpu else []), "nbformat": 4, "nbformat_minor": 5, "metadata": {
        **({"accelerator": "GPU"} if gpu else {}), "colab": {}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}}, ensure_ascii=False, indent=1), encoding="utf-8")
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
          gpu="G4 GPU (verilmezse A100 veya L4)", min_gb=20)
    test = pack_cells()
    write("4_egitim.ipynb", "Sezgi 4: v0.2 ana eğitimi",
          "A100 (40 ya da 80 GB) ya da G4 gerekir; daha küçük kart gelirse oturum hemen kapanır, yeniden dene. Eğitim yaklaşık 8–11 saat sürer, "
          "ardından sınavlar yapılır (yaklaşık 1 saat) ve bütün grafikler, tablolar ve matrisler en altta gösterilir. " + again +
          " Sonucu ekranda göremediysen `5_rapor.ipynb` aynı raporu yeniden gösterir.",
          test + [job("main"), code_cell(SHOW)], files=list(dict.fromkeys([*FILES, *REPORT, "scripts/measure_val.py"])))
    write("5_rapor.ipynb", "Sezgi 5: eğitim raporu",
          "Ekran kartı gerekmez: **Çalışma zamanı türü → CPU** seç, **Tümünü çalıştır** de, Drive iznini onayla. Eğitim sürerken de çalışır, o zaman yalnızca o ana "
          "kadarki eğrileri gösterir; eğitimi etkilemez.\n\nRaporun tamamı Drive'da `sezgi_v02/v02/sezgi_v02_rapor.zip` dosyasına da yazılır. Yorumlanması için "
          "bu dosyayı indirip projede `outputs` klasörüne koy.",
          test + [code_cell("print(subprocess.run([sys.executable, 'scripts/report_run.py', '--run', f'{OUT}/v02', '--pack', 'eval_data'], "
                            "capture_output=True, text=True, check=True).stdout)"), code_cell(SHOW)],
          gpu="", files=REPORT)


if __name__ == "__main__":
    main()
