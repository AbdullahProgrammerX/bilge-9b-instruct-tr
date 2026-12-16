"""Build the public files of the Turkish tool-calling test (Hugging Face dataset turkish-tool-calling-test).

Input: eval/tooltr/items.jsonl and tools.json (made by build_tooltr.py), eval/tooltr/score.py, docs/TOOLTR_CARD.md.
Output (default outputs/hf_tooltr): README.md, score.py, data/test.jsonl.

Each row carries the conversation twice:
- messages + tools: the standard chat form, for a model's own chat template (apply_chat_template(messages, tools=tools));
- prompt: the exact messages of the published runs, tools written into the system message as text and earlier calls as
  <tool_call> text, so the numbers in the card can be reproduced.
Nested fields are JSON strings, because their value types differ from row to row and the dataset viewer needs one type.

  python scripts/build_tooltr_release.py [--out outputs/hf_tooltr]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bilgetr import tooltr  # noqa: E402

SRC = ROOT / "eval/tooltr"


def standard_messages(system: str, turns: list[dict]) -> list[dict]:
    out, last_calls = [{"role": "system", "content": system}], []
    for t in turns:
        if t["role"] == "assistant" and t.get("tool_calls"):
            last_calls = t["tool_calls"]
            out.append({"role": "assistant", "content": t.get("content") or "",
                        "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                       for c in last_calls]})
        elif t["role"] == "tool":
            out.append({"role": "tool", "name": last_calls[0]["name"] if len(last_calls) == 1 else None, "content": t["content"]})
        else:
            out.append({"role": t["role"], "content": t["content"]})
    return out


def expected(it: dict) -> dict:
    if "calls" in it:
        return {"action": "call", "calls": it["calls"]}
    if "ask" in it:
        return {"action": "ask", "keywords": it["ask"]}
    return {"action": "answer", "keywords": it.get("must", [])}


def rows() -> list[dict]:
    lib = json.loads((SRC / "tools.json").read_text(encoding="utf-8"))
    raw = [json.loads(line) for line in (SRC / "items.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = {p["id"]: p["messages"] for p in tooltr.load(SRC)}
    out = []
    for it in raw:
        stem, _, kind = it["id"].partition("-")
        out.append({
            "id": it["id"],
            "category": it["cat"],
            "kind": kind or it["cat"],
            "pair": stem if it["cat"] in ("full", "missing") else None,
            "request": next(t["content"] for t in reversed(it["turns"]) if t["role"] == "user"),
            "messages": json.dumps(standard_messages(lib["system"], it["turns"]), ensure_ascii=False),
            "tools": json.dumps([lib["tools"][n] for n in it["tools"]], ensure_ascii=False),
            "prompt": json.dumps(prompts[it["id"]], ensure_ascii=False),
            "expected": json.dumps(expected(it), ensure_ascii=False),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/hf_tooltr")
    ap.add_argument("--draft", action="store_true", help="allow a card whose review statement is still missing")
    a = ap.parse_args()
    if "<!--" in (ROOT / "docs/TOOLTR_CARD.md").read_text(encoding="utf-8") and not a.draft:
        sys.exit("the card still has a placeholder (the author's review statement); release only after the review")
    (a.out / "data").mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows())
    (a.out / "data/test.jsonl").write_text(data, encoding="utf-8", newline="\n")
    shutil.copyfile(SRC / "score.py", a.out / "score.py")
    shutil.copyfile(ROOT / "docs/TOOLTR_CARD.md", a.out / "README.md")
    for name in ("data/test.jsonl", "score.py", "README.md"):
        print(hashlib.sha256((a.out / name).read_bytes()).hexdigest()[:16], name)


if __name__ == "__main__":
    main()
