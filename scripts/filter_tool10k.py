"""v0.2 data: keep only the Tool10k conversations in which every argument value occurs in the conversation (log 024).

Tool10k always calls at once and often invents what the user did not say. A conversation is kept if every value of its
calls is found in the earlier turns or the tool definitions (the lexical check of measure_ungrounded_args.py). The check
is strict on purpose: it also drops correct inferences. Every other source passes through byte for byte, in the same
order. The input folder is not changed; the removed lines are written next to the result.

  python scripts/filter_tool10k.py --data data/processed --out data/v02 --report docs/data_filter_v02.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_ungrounded_args import leaves, norm  # noqa: E402


def grounded(rec: dict) -> bool:
    ctx = norm(json.dumps(rec["tools"], ensure_ascii=False))
    for m in rec["messages"]:
        if any(norm(v) not in ctx for c in m.get("tool_calls") or [] for v in leaves(c["arguments"])):
            return False
        ctx += norm(json.dumps([m.get("content"), m.get("tool_calls")], ensure_ascii=False).replace("\\n", " "))
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("data/v02"))
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args()
    if a.out.resolve() == a.data.resolve():
        sys.exit("--out must differ from --data: the input stays as it is")
    a.out.mkdir(parents=True, exist_ok=True)
    before, after, removed = collections.Counter(), collections.Counter(), []
    with (a.data / "train.jsonl").open("rb") as f, (a.out / "train.jsonl").open("wb") as keep, \
            (a.out / "removed_tool10k.jsonl").open("wb") as drop:
        for line in f:
            r = json.loads(line)
            before[r["source"]] += 1
            if r["source"] == "tool10k" and not grounded(r):
                removed.append(r["id"])
                drop.write(line)
            else:
                after[r["source"]] += 1
                keep.write(line)
    shutil.copyfile(a.data / "val.jsonl", a.out / "val.jsonl")  # unchanged: validation loss stays comparable with v0.1
    report = {"rule": "tool10k: keep if every argument value occurs in the earlier turns or the tool definitions",
              "before": dict(before), "after": dict(after), "removed": len(removed),
              "train_before": sum(before.values()), "train_after": sum(after.values()),
              "sha256_removed_ids_sorted": hashlib.sha256("\n".join(sorted(removed)).encode()).hexdigest()}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if a.report:
        a.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
