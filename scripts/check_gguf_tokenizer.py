"""Compare llama.cpp's tokenization of a GGUF file with the original Hugging Face tokenizer.

  python scripts/check_gguf_tokenizer.py --gguf sezgi.gguf --model $MODEL --llama-tokenize build/bin/llama-tokenize
"""
import argparse
import ast
import subprocess
import tempfile
from pathlib import Path

TEXTS = ["Ankara'da, Türkiye'nin ve Ali'den İstanbul'daki Ayşe'mle; Işık'tan 12345,67 TL ve %20'si.",
         "<|im_start|>user\nMerhaba! Nasılsın?\n\nYarın 14.30'da görüşelim mi?<|im_end|>\n<|im_start|>assistant\n",
         "<tool_call>\n{\"name\": \"hava_durumu\", \"arguments\": {\"sehir\": \"Iğdır\"}}\n</tool_call>",
         "def f(x):\n    return x**2  # kare\n\n\n\tsekme 😀 ğüşiöç ĞÜŞİÖÇ don't we'll"]

if __name__ == "__main__":
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--llama-tokenize", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    bad = 0
    for t in TEXTS:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "t.txt"
            f.write_bytes(t.encode("utf-8"))
            out = subprocess.run([a.llama_tokenize, "-m", a.gguf, "-f", str(f), "--ids", "--log-disable"],
                                 capture_output=True, text=True, check=True).stdout
        got, want = ast.literal_eval(out.strip().splitlines()[-1]), tok(t, add_special_tokens=False)["input_ids"]
        if got != want:
            bad += 1
            print("DIFFERENT", repr(t[:60]), got[:40], want[:40], sep="\n  ")
    print(f"{len(TEXTS) - bad} of {len(TEXTS)} texts tokenized identically")
    raise SystemExit(bool(bad))
