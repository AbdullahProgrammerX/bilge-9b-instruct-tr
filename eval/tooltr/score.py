"""Score answers to the Turkish tool-calling test (turkish-tool-calling-test). Standard library only.

  python score.py test.jsonl answers.jsonl [--details out.jsonl]

answers.jsonl holds one JSON object per line: {"id": "<item id>", "output": "<the model's raw answer text>"}.
A call counts when it is written as {"name": ..., "arguments": {...}} inside <tool_call></tool_call> tags or as such a
JSON object anywhere in the text. Plain JSON costs only the format score, so models with another tool format are not
penalised for the format alone. The scoring follows bilgetr/tooltr.py of the Sezgi project; tests/test_tooltr_release.py
checks that both give the same result on the stored answers of four models.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata

OPEN, CLOSE = "<tool_call>", "</tool_call>"
CATEGORIES = ("full", "missing", "multi", "none", "followup")
# a request for information does not always end with a question mark
_REQUEST = re.compile(r"\?|belirt|söyle|paylaş|yazar|yazın|yazman|ver(ir|in|men|ebil)|ilet|gerek|lazım|ihtiya|öğren|bilmem|bilgi", re.I)


def fold(s: str) -> str:
    """Lower case without diacritics or punctuation, so 'İzmir' = 'izmir' and 'Muğla' = 'Mugla'."""
    s = unicodedata.normalize("NFKD", s.replace("İ", "i").replace("I", "i").replace("ı", "i").lower())
    return " ".join(re.sub(r"[^\w\s]", " ", "".join(c for c in s if not unicodedata.combining(c))).split())


def tagged_calls(text: str) -> list[dict]:
    calls, start = [], 0
    while (i := text.find(OPEN, start)) >= 0 and (j := text.find(CLOSE, i)) >= 0:
        try:
            obj = json.loads(text[i + len(OPEN):j].strip())
            if not isinstance(obj, dict):
                raise ValueError
            calls.append({"name": obj.get("name"), "arguments": obj.get("arguments", {})})
        except ValueError:
            calls.append({"name": None, "arguments": None})
        start = j + len(CLOSE)
    return calls


def find_calls(text: str) -> tuple[list[dict], bool]:
    """(calls, format_ok). Tagged calls first; without any, JSON objects that look like calls anywhere in the text."""
    calls = tagged_calls(text)
    if calls:
        ok = all(isinstance(c["name"], str) and isinstance(c["arguments"], dict) for c in calls)
        return calls, ok and text.count(OPEN) == len(calls)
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
    """want is a list of accepted values, or {"has": [...]}: a text that contains every listed part."""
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
    """Every expected call exactly once and nothing else, in any order."""
    left = list(want)
    for c in calls:
        hit = next((w for w in left if call_ok(c, w)), None)
        if hit is None:
            return False
        left.remove(hit)
    return not left


def score(item: dict, text: str) -> dict:
    exp, names = item["expected"], [t["function"]["name"] for t in item["tools"]]
    calls, format_ok = find_calls(text)
    # an unfinished or pythonic call is still an attempt to call: it must not pass as "asked" or "answered"
    tried = bool(calls) or OPEN in text or any(re.search(rf"\b{re.escape(n)}\s*\(", text) for n in names)
    t = fold(text)
    out = {"id": item["id"], "category": item["category"], "tried_call": tried, "n_calls": len(calls)}
    if exp["action"] == "call":
        out["right_tool"] = sorted(str(c["name"]) for c in calls) == sorted(w["name"] for w in exp["calls"])
        out["correct"] = all_match(calls, exp["calls"])
        out["format_ok"] = format_ok
    elif exp["action"] == "ask":
        out["correct"] = not tried and bool(_REQUEST.search(text)) and any(fold(k) in t for k in exp["keywords"])
    else:
        out["correct"] = not tried and bool(t) and (not exp["keywords"] or any(fold(k) in t for k in exp["keywords"]))
    return out


def summary(rows: list[dict], items: dict[str, dict]) -> dict:
    res = {"items": len(rows), "correct": sum(r["correct"] for r in rows)}
    for c in CATEGORIES:
        rs = [r for r in rows if r["category"] == c]
        res[c] = f"{sum(r['correct'] for r in rs)}/{len(rs)}"
    pairs: dict[str, dict] = {}
    for r in rows:
        p = items[r["id"]].get("pair")
        if p:
            pairs.setdefault(p, {})[r["category"]] = r["correct"]
    full = [p for p in pairs.values() if len(p) == 2]
    res["pairs"] = f"{sum(all(p.values()) for p in full)}/{len(full)}"
    calls = [r for r in rows if "format_ok" in r and r["n_calls"]]
    res["format_ok"] = f"{sum(r['format_ok'] for r in calls)}/{len(calls)}"
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("test")
    ap.add_argument("answers")
    ap.add_argument("--details", help="write one scored row per item here")
    a = ap.parse_args()
    items = {it["id"]: it for it in map(json.loads, open(a.test, encoding="utf-8")) if it}
    for it in items.values():
        it["tools"], it["expected"] = json.loads(it["tools"]), json.loads(it["expected"])
    answers = {r["id"]: r["output"] for r in map(json.loads, open(a.answers, encoding="utf-8"))}
    if set(answers) != set(items):
        sys.exit(f"answers cover {len(set(answers) & set(items))} of {len(items)} items; extra: {sorted(set(answers) - set(items))[:5]}")
    rows = [score(items[i], answers[i]) for i in items]
    if a.details:
        with open(a.details, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(json.dumps(summary(rows, items), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
