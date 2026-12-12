"""Scoring for the Turkish tool-calling test (eval/tooltr, built by scripts/build_tooltr.py).

The action (call / ask / answer), the tool, the arguments and the output format are scored separately. A call written as
plain JSON without <tool_call> tags still counts for the action and the arguments; only `format_ok` is lost. Otherwise a
model trained with another tool format would look as if it could not choose tools at all.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from .chat_format import TOOL_CALL_OPEN, parse_tool_calls, render_assistant, render_system

CATEGORIES = ("full", "missing", "multi", "none", "followup")
# a request for information does not always end with a question mark
_REQUEST = re.compile(r"\?|belirt|söyle|paylaş|yazar|yazın|yazman|ver(ir|in|men|ebil)|ilet|gerek|lazım|ihtiya|öğren|bilmem|bilgi", re.I)


def fold(s: str) -> str:
    """Lower case without diacritics or punctuation, so 'İzmir' = 'izmir' and 'Muğla' = 'Mugla'."""
    s = unicodedata.normalize("NFKD", s.replace("İ", "i").replace("I", "i").replace("ı", "i").lower())
    return " ".join(re.sub(r"[^\w\s]", " ", "".join(c for c in s if not unicodedata.combining(c))).split())


def load(root: Path) -> list[dict]:
    root = Path(root)
    lib = json.loads((root / "tools.json").read_text(encoding="utf-8"))
    items = []
    for line in (root / "items.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        it = json.loads(line)
        system = render_system(lib["system"], [lib["tools"][n] for n in it["tools"]])
        # earlier assistant calls become text, so every chat template shows the same conversation
        turns = [{"role": t["role"], "content": render_assistant(t) if t["role"] == "assistant" else t["content"]}
                 for t in it["turns"]]
        items.append({"id": it["id"], "messages": [{"role": "system", "content": system}, *turns],
                      "gold": {k: it[k] for k in ("cat", "tools", "calls", "ask", "must") if k in it}})
    return items


def find_calls(text: str) -> tuple[list[dict], bool]:
    """(calls, format_ok). Tagged calls first; without any, JSON objects that look like calls anywhere in the text."""
    calls = parse_tool_calls(text)
    if calls:
        ok = all(isinstance(c["name"], str) and isinstance(c["arguments"], dict) for c in calls)
        return calls, ok and text.count(TOOL_CALL_OPEN) == len(calls)
    dec, i = json.JSONDecoder(), 0
    while (i := text.find("{", i)) >= 0:
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
        args = fn.get("arguments", fn.get("parameters"))
        if isinstance(fn.get("name"), str) and isinstance(args, dict):
            calls.append({"name": fn["name"], "arguments": args})
            i = end
        else:
            i += 1  # the call may be nested, e.g. {"tool_calls": [...]}
    return calls, False


def value_ok(value, want) -> bool:
    if isinstance(want, dict):
        return isinstance(value, str) and all(fold(x) in fold(value) for x in want["has"])
    for w in want:
        if isinstance(w, str):
            if isinstance(value, str) and fold(value) == fold(w):
                return True
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value - w) < 1e-6:
            return True
    return False


def call_ok(call: dict, want: dict) -> bool:
    a = call["arguments"]
    return (call["name"] == want["name"] and isinstance(a, dict) and set(a) == set(want["arguments"])
            and all(value_ok(a[k], v) for k, v in want["arguments"].items()))


def all_match(calls: list[dict], want: list[dict]) -> bool:
    """Every wanted call exactly once and nothing else, in any order (the sets are tiny, greedy is enough)."""
    left = list(want)
    for c in calls:
        hit = next((w for w in left if call_ok(c, w)), None)
        if hit is None:
            return False
        left.remove(hit)
    return not left


def score(gold: dict, text: str) -> dict:
    calls, format_ok = find_calls(text)
    # an unfinished or pythonic call is still an attempt to call: it must not pass as "asked" or "answered"
    tried = bool(calls) or TOOL_CALL_OPEN in text or any(re.search(rf"\b{re.escape(n)}\s*\(", text) for n in gold["tools"])
    t = fold(text)
    out = {"cat": gold["cat"], "tried_call": tried, "n_calls": len(calls)}
    if "calls" in gold:
        want = gold["calls"]
        out["right_tool"] = sorted(str(c["name"]) for c in calls) == sorted(w["name"] for w in want)
        out["correct"] = all_match(calls, want)
        out["format_ok"] = format_ok
    elif "ask" in gold:
        out["correct"] = not tried and bool(_REQUEST.search(text)) and any(fold(k) in t for k in gold["ask"])
    else:
        out["correct"] = not tried and bool(t) and ("must" not in gold or any(fold(k) in t for k in gold["must"]))
    return out


def pair_accuracy(rows: list[dict]) -> tuple[int, int]:
    """(pairs with both the complete and the incomplete request right, pairs)."""
    by: dict[str, dict] = {}
    for r in rows:
        stem, _, kind = r["id"].partition("-")
        if kind in ("full", "missing"):
            by.setdefault(stem, {})[kind] = r["correct"]
    pairs = [p for p in by.values() if len(p) == 2]
    return sum(all(p.values()) for p in pairs), len(pairs)
