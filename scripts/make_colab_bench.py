"""Write outputs/colab/colab_hiz.ipynb: scripts/bench_speed.py on a free Colab T4 (used when Kaggle's GPU queue is stuck)."""
import ast
from pathlib import Path

from make_colab_bundle import ROOT, code_cell

import json

FILES = ["bilgetr/__init__.py", "bilgetr/chat_format.py", "bilgetr/tool_tokens.py", "scripts/train_sft.py", "scripts/bench_speed.py"]
PIP = "!pip install -q -U transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 bitsandbytes==0.51.0"  # as in kaggle_job.py
TEXT = ("# Sezgi hız ölçümü (Colab)\n\n1. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seç.\n"
        "2. Soldaki **anahtar simgesi**: `HF_TOKEN` gizli anahtarını ekle (Bilge izinli bir depo) ve not defteri erişimini aç.\n"
        "3. **Çalışma zamanı → Tümünü çalıştır**.\n4. Bitince en alttaki çıktıyı kopyalayıp gönder.\n\nDrive gerekmez.")


def main() -> None:
    assert PIP[len("!pip install -q -U "):] in (ROOT / "scripts/kaggle_job.py").read_text(encoding="utf-8"), "versions differ from the Kaggle jobs"
    cells = [{"cell_type": "markdown", "metadata": {}, "source": TEXT},
             code_cell("!nvidia-smi -L\nimport os\nos.makedirs('/content/sezgi/bilgetr', exist_ok=True); os.makedirs('/content/sezgi/scripts', exist_ok=True)\n%cd /content/sezgi"),
             code_cell(PIP)]
    for f in FILES:
        src = (ROOT / f).read_text(encoding="utf-8")
        ast.parse(src)
        cells.append(code_cell(f"%%writefile {f}\n{src or '# package'}"))
    cells += [code_cell("# the base model is gated; child processes read the token from the environment\n"
                        "from google.colab import userdata\nos.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')\n"
                        "from huggingface_hub import hf_hub_download\nhf_hub_download('BILGEM-AI/Bilge-9B-base', 'config.json'); print('model erişimi tamam')"),
              code_cell("!USE_HUB_KERNELS=0 python scripts/bench_speed.py --model BILGEM-AI/Bilge-9B-base --out bench.json"),
              code_cell("print(open('bench.json').read())")]
    out = ROOT / "outputs/colab/colab_hiz.ipynb"
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
