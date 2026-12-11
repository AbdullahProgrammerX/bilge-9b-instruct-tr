"""Download the raw source files of the v0.1 data mix into data/raw/ (git-ignored).

Usage: python scripts/download_raw.py [--out data/raw]
Requires an HF token with read access (huggingface-cli login).
"""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

SOURCES = {
    "marul": ("MarulAI/Marul-SFT-TR", ["marul_sft_tr.jsonl", "LICENSE", "NOTICE"]),
    "euromultisynth": ("openeurollm/EuroMultiSynth-Instruct", ["data/tr/train-00000-of-00001.parquet"]),
    "aya": ("CohereLabs/aya_dataset", ["data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"]),
    "tool10k": ("atasoglu/turkish-tool-calling-10k", ["data/train-00000-of-00001.parquet"]),
    # evaluation sets: used only for decontamination and evaluation, never for training
    "eval/ARC-Challenge-TR": ("BILGEM-AI/ARC-Challenge-TR", ["ARC-Challenge-TR.json"]),
    "eval/GSM8K-TR": ("BILGEM-AI/GSM8K-TR", ["test_translated.json"]),
    "eval/Hellaswag-TR": ("BILGEM-AI/Hellaswag-TR", ["HellaSwag-TR.json"]),
    "eval/PIQA-TR": ("BILGEM-AI/PIQA-TR", ["data/train.jsonl", "data/validation.jsonl"]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--only", nargs="*", default=list(SOURCES))
    args = ap.parse_args()
    for name in args.only:
        repo, files = SOURCES[name]
        for f in files:
            p = hf_hub_download(repo, f, repo_type="dataset", local_dir=Path(args.out) / name)
            print(f"{name}: {p} ({Path(p).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
