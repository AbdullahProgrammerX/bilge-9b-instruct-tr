"""Data for the LoRA rank comparison on Kaggle (job `rank` in scripts/kaggle_job.py).

Writes the same rows that `train_sft.py --max-train 6200` would sample from the v0.2 pool, so that only they are uploaded,
and the whole validation file. The GSM8K translation is not in this pool.

  python scripts/make_rank_data.py && kaggle datasets create -p outputs/kaggle_rank
"""
import json
import shutil
from collections import Counter
from pathlib import Path

from train_sft import load_jsonl

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "data/v02_train", ROOT / "outputs/kaggle_rank"

if __name__ == "__main__":
    rows = load_jsonl(SRC / "train.jsonl", 6200, 42, keep_sources=("identity",))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "train.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    shutil.copy(SRC / "val.jsonl", OUT / "val.jsonl")
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "sezgi-rank-data", "id": "doganabdullah/sezgi-rank-data", "licenses": [{"name": "other"}]}), encoding="utf-8")
    print(len(rows), dict(Counter(r["source"] for r in rows)))
