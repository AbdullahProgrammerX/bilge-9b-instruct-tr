"""Final v0.2 training file: the filtered pool plus the approved additions (log 026).

Drops an addition whose first user turn is already in the pool, the validation file or an earlier addition, shuffles with a
fixed seed and writes the SHA-256 of the result, which every training session has to verify.

  python scripts/merge_v02.py --report docs/data_v02.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sft_data import first_user_key, validate  # noqa: E402



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=Path("data/v02"))
    ap.add_argument("--extra", type=Path, default=Path("data/extra_v02"))
    ap.add_argument("--sets", nargs="+", default=["math", "rules"], help="gsm8k is left out: its translator is unknown (log 026)")
    ap.add_argument("--out", type=Path, default=Path("data/v02_final"))
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--tokenizer", default=None, help="count tokens as the trainer sees them")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    lines = (a.pool / "train.jsonl").read_text(encoding="utf-8").splitlines()
    seen = {first_user_key(json.loads(x)) for x in lines}
    seen |= {first_user_key(json.loads(x)) for x in open(a.pool / "val.jsonl", encoding="utf-8")}
    added, dropped, n_pool = Counter(), Counter(), len(lines)
    for s in a.sets:
        for x in (a.extra / f"{s}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(x)
            k = first_user_key(r)
            if why := ("duplicate_question" if k in seen else validate(r)):
                dropped[f"{s}: {why}"] += 1
                continue
            seen.add(k)
            added[s] += 1
            lines.append(x)
    random.Random(a.seed).shuffle(lines)
    ids = [json.loads(x)["id"] for x in lines]
    assert len(ids) == len(set(ids)), "duplicate ids"
    a.out.mkdir(parents=True, exist_ok=True)
    data = ("\n".join(lines) + "\n").encode()
    (a.out / "train.jsonl").write_bytes(data)
    shutil.copyfile(a.pool / "val.jsonl", a.out / "val.jsonl")
    rep = {"pool": n_pool, "added": dict(added), "dropped": dict(dropped), "train": len(lines),
           "sources": dict(Counter(json.loads(x)["source"] for x in lines)), "sha256_train": hashlib.sha256(data).hexdigest(),
           "sha256_val": hashlib.sha256((a.out / "val.jsonl").read_bytes()).hexdigest()}
    if a.tokenizer:
        from transformers import AutoTokenizer

        from bilgetr.chat_format import render_segments
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        n = []
        for x in lines:
            r = json.loads(x)
            t = [s for s, _ in render_segments(r["messages"], r["tools"])]
            n.append(sum(len(i) for i in tok(t, add_special_tokens=False)["input_ids"]))
        rep["tokens"] = {"total": sum(n), "total_cut_at_2048": sum(min(i, 2048) for i in n), "longer_than_2048": sum(i > 2048 for i in n),
                         "longest": max(n)}
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if a.report:
        a.report.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
