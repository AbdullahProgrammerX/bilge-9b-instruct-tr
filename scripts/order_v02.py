"""Order the final v0.2 file so that training on its first N rows is a fair choice of any size.

First the small sets that must not be thinned out (identity, checked tool data, checked maths, rules), then everything else
in random order. scripts/v02_session.py decides N from the measured speed. Nothing is added, removed or changed.

  python scripts/order_v02.py --tokenizer <dir> --report docs/data_v02_order.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path


def order(rows: list[tuple[str, dict]], keep_ids: set[str], seed: int) -> tuple[list[tuple[str, dict]], int]:
    """(rows in the new order, number of rows in the priority part)."""
    first = [x for x in rows if x[1]["source"] in ("identity", "tool10k") or x[1]["id"] in keep_ids]
    rest = [x for x in rows if not (x[1]["source"] in ("identity", "tool10k") or x[1]["id"] in keep_ids)]
    random.Random(seed).shuffle(rest)
    return first + rest, len(first)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/v02_final"))
    ap.add_argument("--extra", type=Path, default=Path("data/extra_v02"))
    ap.add_argument("--out", type=Path, default=Path("data/v02_train"))
    ap.add_argument("--sets", nargs="+", default=["math", "rules"], help="additions that belong to the priority part")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    from bilgetr.chat_format import render_segments
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    lines = (a.data / "train.jsonl").read_text(encoding="utf-8").splitlines()
    keep = {json.loads(x)["id"] for s in a.sets for x in (a.extra / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()}
    rows, n_first = order([(x, json.loads(x)) for x in lines], keep, a.seed)
    assert sorted(x for x, _ in rows) == sorted(lines), "rows changed"
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "train.jsonl").write_bytes(("\n".join(x for x, _ in rows) + "\n").encode())
    shutil.copyfile(a.data / "val.jsonl", a.out / "val.jsonl")
    lengths = []
    for _, r in rows:
        ids = tok([s for s, _ in render_segments(r["messages"], r["tools"])], add_special_tokens=False)["input_ids"]
        lengths.append(sum(map(len, ids)))
    (a.out / "lengths.json").write_text(json.dumps(lengths), encoding="utf-8")
    sha = {f: hashlib.sha256((a.out / f).read_bytes()).hexdigest() for f in ("train.jsonl", "val.jsonl", "lengths.json")}
    rep = {"rows": len(rows), "priority_rows": n_first, "tokens": sum(lengths), "sha256": sha,
           "first_n": {str(n): {"tokens": sum(lengths[:n]), "sources": dict(Counter(r["source"] for _, r in rows[:n]))}
                       for n in (76_800, 86_400, len(rows))}}
    print(json.dumps(rep, indent=2))
    if a.report:
        a.report.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
