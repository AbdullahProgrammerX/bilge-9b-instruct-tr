"""Overlap of the Turkish tool-calling test with the training pool: tool names, whole requests, word 5-grams."""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def words(s: str) -> list[str]:
    return re.findall(r"\w+", s.replace("İ", "i").replace("I", "ı").lower())


def main() -> None:
    items = [json.loads(line) for line in open(ROOT / "eval/tooltr/items.jsonl", encoding="utf-8")]
    names = set(json.loads((ROOT / "eval/tooltr/tools.json").read_text(encoding="utf-8"))["tools"])
    requests = [(it["id"], words(t["content"])) for it in items for t in it["turns"] if t["role"] == "user"]
    whole = {" ".join(w) for _, w in requests if len(w) >= 3}
    grams = {tuple(w[i:i + 5]) for _, w in requests for i in range(len(w) - 4)}
    name_hits, whole_hits, gram_hits = Counter(), Counter(), Counter()
    for split in ("train", "val"):
        for line in open(ROOT / f"data/processed/{split}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            name_hits.update({t["function"]["name"] for t in r["tools"] or []} & names)
            for m in r["messages"]:
                if m["role"] == "user":
                    w = words(m["content"])
                    whole_hits.update({" ".join(w)} & whole)
                    gram_hits.update({tuple(w[i:i + 5]) for i in range(len(w) - 4)} & grams)
    out = {"tool_names": len(names), "tool_names_in_pool": dict(name_hits), "requests": len(requests),
           "whole_requests_in_pool": dict(whole_hits), "word_5grams": len(grams),
           "word_5grams_in_pool": {" ".join(k): v for k, v in gram_hits.most_common()}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "eval/tooltr/leakage.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
