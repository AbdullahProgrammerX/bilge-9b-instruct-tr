"""Write outputs/colab/colab_hiz_ceviri.ipynb for a free Colab T4: the speed benchmark (scripts/bench_speed.py, about 15 minutes
plus the model download), then the GSM8K translation (scripts/translate_gsm8k.py). Results go to the user's Drive."""
import ast
import json

from make_colab_bundle import ROOT, code_cell

FILES = ["bilgetr/__init__.py", "bilgetr/chat_format.py", "bilgetr/tool_tokens.py", "scripts/train_sft.py", "scripts/bench_speed.py",
         "scripts/translate_gsm8k.py"]
PIP = "!pip install -q -U transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 bitsandbytes==0.51.0"  # as in kaggle_job.py
TEXT = """# Sezgi: hız ölçümü + GSM8K çevirisi (Colab)

1. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seç.
2. Soldaki **anahtar simgesi**: `HF_TOKEN` için not defteri erişimini aç.
3. **Çalışma zamanı → Tümünü çalıştır**, Drive iznini onayla. Sekme açık kalsın.

Sonuçlar Drive'da `sezgi_gsm8k` klasörüne yazılır. Bağlantı koparsa veya süre dolarsa yeniden **Tümünü çalıştır** de: biten hız ölçümü atlanır, çeviri kaldığı yerden devam eder."""
LOGIN = """# Bilge izinli bir model; alt süreçler anahtarı ortamdan okur, ekrana yazılmaz
from google.colab import drive, userdata
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/sezgi_gsm8k'
os.makedirs(OUT, exist_ok=True)
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
from huggingface_hub import hf_hub_download
hf_hub_download('BILGEM-AI/Bilge-9B-base', 'config.json'); print('model erişimi tamam')"""
BENCH = """if not os.path.exists(f'{OUT}/bench.json'):
    !USE_HUB_KERNELS=0 python scripts/bench_speed.py --model BILGEM-AI/Bilge-9B-base --out {OUT}/bench.json
!cat {OUT}/bench.json"""
TRANSLATE = "!python scripts/translate_gsm8k.py --model 12b --parallel 12 --hours 6 --out {OUT}/12b.jsonl"
SHOW = """import json, random
rows = [json.loads(x) for x in open(f'{OUT}/12b.jsonl', encoding='utf-8') if x.strip()]
ok = [r for r in rows if not r['problem']]
print(len(rows), 'soru çevrildi,', len(ok), 'tanesi denetimden geçti')
for r in random.sample(ok, min(5, len(ok))):
    print('\\n---', r['i'], '\\n' + r['soru'], '\\n\\n' + r['cozum'], '\\nCevap:', r['sonuc'])"""


def main() -> None:
    assert PIP[len("!pip install -q -U "):] in (ROOT / "scripts/kaggle_job.py").read_text(encoding="utf-8"), "versions differ from the Kaggle jobs"
    cells = [{"cell_type": "markdown", "metadata": {}, "source": TEXT},
             code_cell("import os, subprocess\nassert subprocess.run('nvidia-smi', shell=True).returncode == 0, 'GPU yok: çalışma zamanı türünü T4 GPU yap'\n"
                       "os.makedirs('/content/sezgi/bilgetr', exist_ok=True); os.makedirs('/content/sezgi/scripts', exist_ok=True)\n%cd /content/sezgi"),
             code_cell(LOGIN), code_cell(PIP)]
    for f in FILES:
        src = (ROOT / f).read_text(encoding="utf-8")
        ast.parse(src)
        cells.append(code_cell(f"%%writefile {f}\n{src or '# package'}"))
    cells += [code_cell(BENCH), code_cell(TRANSLATE), code_cell(SHOW)]
    out = ROOT / "outputs/colab/colab_hiz_ceviri.ipynb"
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "outputs/colab/colab_hiz.ipynb").unlink(missing_ok=True)  # replaced by the combined notebook
    print(out, f"{out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
