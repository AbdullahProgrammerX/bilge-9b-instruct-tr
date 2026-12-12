"""Build outputs/colab/sezgi_colab.zip: everything the Colab evaluation needs in one private upload.

Contents: bilgetr/ + the evaluation script, the Sezgi adapter, the benchmark files and the tool-call
validation items. Also writes outputs/colab/colab_eval.ipynb: the notebook plus the current evaluation code, so a code
change only needs a new notebook, not another 177 MB upload. `--tools` writes only outputs/colab/colab_tools.ipynb, the same
notebook for the Turkish tool-calling test, with its own results folder; it uses the zip that is already on Drive. Nothing in it is a secret, but the adapter is unreleased: keep it in a private Drive.
"""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ["ARC-Challenge-TR/ARC-Challenge-TR.json", "GSM8K-TR/test_translated.json",
        "Hellaswag-TR/HellaSwag-TR.json", "PIQA-TR/data/validation.jsonl"]
INLINE = ["bilgetr/chat_format.py", "bilgetr/tooltr.py", "bilgetr/evalsuite.py", "scripts/evaluate.py"]
TOOL_DATA = {"eval/tooltr/tools.json": "eval_data/tooltr/tools.json", "eval/tooltr/items.jsonl": "eval_data/tooltr/items.jsonl"}
ADAPTER = ROOT / "outputs/v01/v01/adapter"


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": source}


def write_notebook(path: Path, tools: bool = False) -> None:
    nb = json.loads((ROOT / "notebooks/colab_eval.ipynb").read_text(encoding="utf-8"))
    files = {f: f for f in INLINE}
    if tools:
        files |= TOOL_DATA
        swaps = [('TASKS = ["arc", "hellaswag", "piqa", "gsm8k"]\nLIMIT = ["gsm8k=400"]', 'TASKS = ["tooltr"]\nLIMIT = ["tooltr=160"]'),
                 ("# Çoktan seçmeli testlerin tamamı, matematikten sabit 400 soru.", "# Türkçe araç testi, 160 soru."),
                 ("MyDrive/sezgi_eval/results", "MyDrive/sezgi_eval/tooltr"), ("`sezgi_eval/results`", "`sezgi_eval/tooltr`"),
                 ("# Sezgi değerlendirme (Colab)", "# Sezgi araç testi (Colab)"),
                 (" Araç testi bu koşuda yok: eldeki soruların çoğunda referans cevap soruda bulunmayan bilgiler içeriyor (günlük 018).", "")]
        for old, new in swaps:
            hits = [c for c in nb["cells"] if old in "".join(c["source"])]
            assert len(hits) == 1, old
            hits[0]["source"] = "".join(hits[0]["source"]).replace(old, new)
    at = 1 + next(i for i, c in enumerate(nb["cells"]) if "drive.mount" in "".join(c["source"]))
    nb["cells"][at:at] = [code_cell('os.makedirs("eval_data/tooltr", exist_ok=True)')] + [
        code_cell(f"%%writefile {dst}\n" + (ROOT / src).read_text(encoding="utf-8")) for src, dst in files.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path, f"{path.stat().st_size / 1e3:.0f} kB")


def main() -> None:
    if "--tools" in sys.argv[1:]:
        return write_notebook(ROOT / "outputs/colab/colab_tools.ipynb", tools=True)
    out = ROOT / "outputs/colab/sezgi_colab.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    version = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("CODE_VERSION", version + "\n")
        for f in sorted((ROOT / "bilgetr").glob("*.py")):
            z.write(f, f"bilgetr/{f.name}")
        z.write(ROOT / "scripts/evaluate.py", "scripts/evaluate.py")
        for name in EVAL:
            z.write(ROOT / "data/raw/eval" / name, f"eval_data/{name}")
        rows = [line for line in open(ROOT / "data/processed/val.jsonl", encoding="utf-8")
                if json.loads(line)["source"] == "tool10k"]
        z.writestr("eval_data/tools_val.jsonl", "".join(rows))
        for name in ("adapter_config.json", "adapter_model.safetensors", "tool_tokens.safetensors"):
            z.write(ADAPTER / name, f"sezgi-v01/{name}")
    write_notebook(out.parent / "colab_eval.ipynb")
    print(f"{out} {out.stat().st_size / 1e6:.0f} MB, code {version}, {len(rows)} tool items")


if __name__ == "__main__":
    main()
