"""Write outputs/colab/6_duzeltme.ipynb: the preference training of v0.3 (log 039). The pairs travel inside the notebook, the
v0.2 adapter is already on the author's Drive, so nothing has to be uploaded.

  python scripts/make_colab_dpo.py --data data/pref
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

from make_colab_bundle import ROOT, code_cell
from make_colab_train import write

FILES = ["bilgetr/__init__.py", "bilgetr/chat_format.py", "bilgetr/tool_tokens.py", "scripts/train_dpo.py", "scripts/colab_train.py",
         "scripts/colab_bg.py", "scripts/colab_job.py", "scripts/colab_dpo.py"]
UNPACK = """import base64, io, zipfile
zipfile.ZipFile(io.BytesIO(base64.b64decode(open('ciftler.b64').read()))).extractall('pref')
print('cevap çiftleri tamam')"""
JOB = """import sys
p = subprocess.Popen([sys.executable, '-u', 'scripts/colab_bg.py', '--dir', '/content/is', '--copy', f'{{OUT}}/is_v03.log', '--',
                        sys.executable, '-u', 'scripts/colab_dpo.py', '--out', OUT, '--sha', '{sha}', '--run', '{run}'],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
for line in p.stdout:
    print(line, end='', flush=True)
code = p.wait()
assert code == 0, 'Is durdu: son satirlari gonder. Oturum 10 dakika sonra kendini kapatir.'"""
NOTE = ("Önce kısa bir deneme yapar ve asıl eğitimin kaç saat süreceğini yazar; 3,5 saatten uzun çıkarsa asıl eğitimi başlatmaz. Her kayıt Drive'da "
        "`sezgi_v02/v03` klasörüne yazılır. **İnternet kesilirse** iş Colab makinesinde sürer: bağlantı gelince yeniden \"Tümünü çalıştır\" de, çalışan işi bulur. "
        "Oturum kapanmışsa son kayıttan devam eder. Bitince çalışma zamanı kendini kapatır.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/pref")
    ap.add_argument("--name", default="6_duzeltme.ipynb")
    ap.add_argument("--run", default="v03", help="folder of the saves on Drive: a new run never meets the saves of another one")
    a = ap.parse_args()
    names = ("pairs.jsonl", "val_pairs.jsonl")
    ids = [{json.loads(x)["id"] for x in (a.data / n).read_text(encoding="utf-8").splitlines()} for n in names]
    assert ids[0] and ids[1] and not ids[0] & ids[1], "no pairs, or a held-out prompt is in the training pairs"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_LZMA) as z:
        for n in names:
            z.write(a.data / n, n)
    text = base64.b64encode(buf.getvalue()).decode()
    sha = json.dumps({n: hashlib.sha256((a.data / n).read_bytes()).hexdigest() for n in names})
    cells = [code_cell("%%writefile ciftler.b64\n" + "\n".join(text[i:i + 20000] for i in range(0, len(text), 20000))), code_cell(UNPACK), code_cell(JOB.format(sha=sha, run=a.run))]
    write(a.name, f"Sezgi: düzeltme eğitimi ({a.run})", NOTE.replace("sezgi_v02/v03", f"sezgi_v02/{a.run}"), cells, files=FILES)
    nb = ROOT / "outputs/colab" / a.name  # the general first step asks for a data file; here there is none
    d = json.loads(nb.read_text(encoding="utf-8"))
    src = d["cells"][0]["source"]
    first = next(x for x in src.splitlines() if x.startswith("1. "))
    d["cells"][0]["source"] = src.replace(first, "1. Dosya yüklemen gerekmiyor: v0.2 Drive'da `sezgi_v02/v02/adapter` klasöründe, cevap çiftleri bu defterin içinde.")
    nb.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
