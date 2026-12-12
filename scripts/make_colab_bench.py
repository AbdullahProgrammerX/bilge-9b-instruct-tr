"""Write the Colab notebooks for v0.2 (log 028). Everything they need is inside; results go to the user's Drive.

outputs/colab/1_deneme.ipynb   which training setting is fastest on this GPU, and 40 trial translations with Gemma 4 26B (Q8)
outputs/colab/2_ceviri.ipynb   the whole GSM8K training split, continues after a lost session
"""
import ast
import json

from make_colab_bundle import ROOT, code_cell

PIP = "!pip install -q -U transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 bitsandbytes==0.51.0"  # as in kaggle_job.py
TRAIN = ["bilgetr/__init__.py", "bilgetr/chat_format.py", "bilgetr/tool_tokens.py", "scripts/train_sft.py", "scripts/bench_config.py", "scripts/bench_lengths.json"]
STEPS = """1. **Çalışma zamanı → Çalışma zamanı türünü değiştir → {gpu}** seç.
2. Soldaki **anahtar simgesi**: `HF_TOKEN` için not defteri erişimini aç.
3. **Çalışma zamanı → Tümünü çalıştır**, Drive iznini onayla. Sekme açık kalsın.

Bitince çalışma zamanı kendini kapatır, boşuna birim harcamaz. Sonuçlar Drive'da `sezgi_v02` klasöründe."""
SETUP = """import os, subprocess, time
assert subprocess.run('nvidia-smi -L', shell=True).returncode == 0, 'GPU yok: çalışma zamanı türünü değiştir'
from google.colab import drive, userdata
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/sezgi_v02'
os.makedirs(OUT, exist_ok=True)
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')  # ekrana yazılmaz
for d in ('bilgetr', 'scripts'): os.makedirs(f'/content/sezgi/{d}', exist_ok=True)
%cd /content/sezgi"""
ACCESS = "from huggingface_hub import hf_hub_download\nhf_hub_download('BILGEM-AI/Bilge-9B-base', 'config.json'); print('model erişimi tamam')"
BENCH = """GPU = subprocess.check_output("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, text=True).strip().replace(' ', '_')
!USE_HUB_KERNELS=0 python scripts/bench_config.py --model BILGEM-AI/Bilge-9B-base --out {OUT}/hiz_{GPU}.json 2>&1 | grep --line-buffered -v Warning | tee {OUT}/hiz_{GPU}.log"""
TRANSLATE = "!python scripts/translate_gsm8k.py --model 26b-q8 --parallel 16 {extra} --out {{OUT}}/26b_q8.jsonl 2>&1 | tee -a {{OUT}}/ceviri.log"
SHOW = """import json, random
rows = [json.loads(x) for x in open(f'{{OUT}}/26b_q8.jsonl', encoding='utf-8') if x.strip()] if os.path.exists(f'{{OUT}}/26b_q8.jsonl') else []
ok = [r for r in rows if not r['problem']]
print(len(rows), 'soru çevrildi,', len(ok), 'tanesi denetimden geçti')
for r in random.sample(ok, min({n}, len(ok))):
    print('\\n---', r['i'], '\\n' + r['soru'], '\\n\\n' + r['cozum'], '\\nCevap:', r['sonuc'])
for r in [r for r in rows if r['problem']][:5]:
    print('\\n!!!', r['problem'], '\\n', r['soru'], '\\n', r['cozum'])"""
STOP = "drive.flush_and_unmount()  # yazılanlar Drive'a ulaşsın\nfrom google.colab import runtime\nruntime.unassign()"


def write(name: str, title: str, gpu: str, files: list[str], cells: list[dict]) -> None:
    nb_cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# {title}\n\n" + STEPS.format(gpu=gpu)}, code_cell(SETUP)]
    for f in files:
        src = (ROOT / f).read_text(encoding="utf-8")
        if f.endswith(".py"):
            ast.parse(src)
        nb_cells.append(code_cell(f"%%writefile {f}\n{src or '# package'}"))
    nb = {"cells": nb_cells + cells + [code_cell(STOP)], "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4"} if "L4" in gpu else {}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
    out = ROOT / "outputs/colab" / name
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e3:.0f} kB")


def main() -> None:
    assert PIP[len("!pip install -q -U "):] in (ROOT / "scripts/kaggle_job.py").read_text(encoding="utf-8"), "versions differ from the Kaggle jobs"
    for old in ("colab_hiz.ipynb", "colab_hiz_ceviri.ipynb"):
        (ROOT / "outputs/colab" / old).unlink(missing_ok=True)
    tr = "scripts/translate_gsm8k.py"
    write("1_deneme.ipynb", "Sezgi 1: hız ve çeviri denemesi", "G4 GPU (verilmezse A100)", TRAIN + [tr],
          [code_cell(PIP), code_cell(ACCESS), code_cell(BENCH), code_cell(TRANSLATE.format(extra="--limit 40 --hours 0.5")), code_cell(SHOW.format(n=12))])
    write("2_ceviri.ipynb", "Sezgi 2: GSM8K çevirisi", "A100 GPU (verilmezse G4)", [tr],
          [code_cell(TRANSLATE.format(extra="--hours 3 --max-total 2.5").replace("26b_q8.jsonl", "gsm8k_tr.jsonl")), code_cell(SHOW.format(n=10).replace("26b_q8.jsonl", "gsm8k_tr.jsonl"))])


if __name__ == "__main__":
    main()
