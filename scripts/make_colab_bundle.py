"""Build outputs/colab/sezgi_colab.zip: everything the Colab evaluation needs in one private upload.

Contents: bilgetr/ + the evaluation script, the Sezgi adapter, the benchmark files and the tool-call
validation items. Also writes outputs/colab/colab_eval.ipynb: the notebook plus the current evaluation code, so a code
change only needs a new notebook, not another 177 MB upload. Nothing in it is a secret, but the adapter is unreleased: keep it in a private Drive.
"""
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ["ARC-Challenge-TR/ARC-Challenge-TR.json", "GSM8K-TR/test_translated.json",
        "Hellaswag-TR/HellaSwag-TR.json", "PIQA-TR/data/validation.jsonl"]
INLINE = ["bilgetr/chat_format.py", "bilgetr/evalsuite.py", "scripts/evaluate.py"]
ADAPTER = ROOT / "outputs/v01/v01/adapter"


def main() -> None:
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
    nb = json.loads((ROOT / "notebooks/colab_eval.ipynb").read_text(encoding="utf-8"))
    at = 1 + next(i for i, c in enumerate(nb["cells"]) if "drive.mount" in c["source"])
    nb["cells"][at:at] = [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                           "source": f"%%writefile {f}\n" + (ROOT / f).read_text(encoding="utf-8")} for f in INLINE]
    (out.parent / "colab_eval.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out} {out.stat().st_size / 1e6:.0f} MB, code {version}, {len(rows)} tool items")


if __name__ == "__main__":
    main()
