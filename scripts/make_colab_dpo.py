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
import sys
import zipfile
from pathlib import Path

from make_colab_bundle import ROOT, code_cell
from make_colab_train import write

FILES = ["bilgetr/__init__.py", "bilgetr/chat_format.py", "bilgetr/tool_tokens.py", "scripts/train_dpo.py", "scripts/colab_train.py",
         "scripts/colab_bg.py", "scripts/colab_job.py", "scripts/colab_dpo.py"]
TEST_FILES = ["scripts/select_save.py", "scripts/score_pref.py", "scripts/evaluate.py", "scripts/run_sezgitest.py", "scripts/colab_v03_tests.py",
              "bilgetr/tooltr.py", "bilgetr/evalsuite.py", "bilgetr/sezgitest.py"]
# test data: the benchmark files of v0.2's Kaggle dataset, the locked skill-test questions, the held-out preference prompts
TEST_DATA = {**{f"eval_data/{p.relative_to(ROOT / 'outputs/kaggle_v02_adapter/eval_data').as_posix()}": p
                for p in sorted((ROOT / "outputs/kaggle_v02_adapter/eval_data").rglob("*")) if p.is_file()},
             "eval/sezgitest/items.jsonl": ROOT / "eval/sezgitest/items.jsonl", "eval/pref_heldout/prompts.jsonl": ROOT / "eval/pref_heldout/prompts.jsonl"}
UNPACK = """import base64, io, zipfile
zipfile.ZipFile(io.BytesIO(base64.b64decode(open('ciftler.b64').read()))).extractall('pref')
if os.path.exists('testler.b64'):
    zipfile.ZipFile(io.BytesIO(base64.b64decode(open('testler.b64').read()))).extractall('.')
print('cevap çiftleri tamam')"""
JOB = """import sys
p = subprocess.Popen([sys.executable, '-u', 'scripts/colab_bg.py', '--dir', '/content/is', '--copy', f'{{OUT}}/is_v03.log', '--',
                        *{cmd}],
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
    ap.add_argument("--tests", action="store_true", help="after the training: choose the save and run every test (colab_v03_tests.py)")
    ap.add_argument("--run", default="v03", help="folder of the saves on Drive: a new run never meets the saves of another one")
    ap.add_argument("--start", default="", help="adapter to continue, as a folder under sezgi_v02 on Drive (default: v0.2)")
    ap.add_argument("--start-sha", default="")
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
    start = f" --start {a.start} --start-sha {a.start_sha}" if a.start else ""
    train = f"'{sys.executable}' -u scripts/colab_dpo.py --out {{OUT}} --sha '{sha}' --run {a.run}{start}".replace(sys.executable, "PY")
    cmd = "['bash', '-c', " + repr(train + (f" && PY -u scripts/colab_v03_tests.py --out {{OUT}} --run {a.run}" if a.tests else "")) + ".replace('PY', sys.executable).replace('{OUT}', OUT)]"
    cells = [code_cell("%%writefile ciftler.b64\n" + "\n".join(text[i:i + 20000] for i in range(0, len(text), 20000)))]
    if a.tests:
        tb = io.BytesIO()
        with zipfile.ZipFile(tb, "w", zipfile.ZIP_LZMA) as z:
            for name, path in TEST_DATA.items():
                z.write(path, name)
        t = base64.b64encode(tb.getvalue()).decode()
        cells.append(code_cell("%%writefile testler.b64\n" + "\n".join(t[i:i + 20000] for i in range(0, len(t), 20000))))
    cells += [code_cell(UNPACK), code_cell(JOB.replace("{cmd}", cmd).replace("{{OUT}}/is_v03.log", "{OUT}/is_" + a.run + ".log"))]
    note = NOTE.replace("sezgi_v02/v03", f"sezgi_v02/{a.run}") + (" Eğitimden sonra kaydı önceden yazılmış kurala göre seçer ve bütün testleri çalıştırır; "
                                                                 "sonuçlar `olcum` klasörüne yazılır." if a.tests else "")
    write(a.name, f"Sezgi: düzeltme eğitimi ({a.run})", note, cells, files=FILES + (TEST_FILES if a.tests else []))
    nb = ROOT / "outputs/colab" / a.name  # the general first step asks for a data file; here there is none
    d = json.loads(nb.read_text(encoding="utf-8"))
    src = d["cells"][0]["source"]
    first = next(x for x in src.splitlines() if x.startswith("1. "))
    d["cells"][0]["source"] = src.replace(first, "1. Dosya yüklemen gerekmiyor: v0.2 Drive'da `sezgi_v02/v02/adapter` klasöründe, cevap çiftleri bu defterin içinde.")
    nb.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
