"""Audit of the tool conversations before v0.2 (read-only): first action per source, and required arguments of the first
calls that the user never gave.

Stricter than measure_ungrounded_args.py (an upper bound): only REQUIRED parameters count, and a value is accepted if any
word of it shares its first 4 letters with the conversation, if a number occurs in it as digits or as a Turkish number
word, if it comes from the tool definition (enum, default, example), or if it looks like a date, a time or a generated
text (more than 8 words). What remains still has to be read: a translated value ("Londra" -> "GB") is also listed.

  python scripts/audit_tool_args.py --data data/processed/train.jsonl --out outputs/tool_audit.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bilgetr.tooltr import fold  # noqa: E402

NUMBER_WORDS = {1: "bir", 2: "iki", 3: "uc", 4: "dort", 5: "bes", 6: "alti", 7: "yedi", 8: "sekiz", 9: "dokuz", 10: "on",
                12: "on iki", 15: "on bes", 20: "yirmi", 25: "yirmi bes", 30: "otuz", 40: "kirk", 50: "elli", 60: "altmis",
                70: "yetmis", 80: "seksen", 90: "doksan", 100: "yuz", 1000: "bin"}
DATE = re.compile(r"\d{4}-\d{2}(-\d{2})?|\d{1,2}[./]\d{1,2}([./]\d{2,4})?|\d{1,2}[:.]\d{2}|T\d{2}:")


def leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v)
    elif x is not None and not isinstance(x, bool):
        yield x


def grounded(v, text: str, words: set[str]) -> bool:
    """text: folded conversation; words: the first 4 letters of each of its words."""
    if isinstance(v, (int, float)) or re.fullmatch(r"-?[\d.,]+", str(v)):
        s = fold(str(int(v) if isinstance(v, float) and v.is_integer() else v)).replace(" ", "")
        if v in (0, 1) or s in text.replace(" ", ""):
            return True
        try:
            return f" {NUMBER_WORDS.get(int(float(v)), '#')}" in f" {text}"
        except ValueError:
            return False
    f = fold(str(v))
    parts = f.split()
    return (not parts or len(parts) > 8 or bool(DATE.search(str(v))) or f in text
            or any(len(p) >= 3 and p[:4] in words for p in parts))


def first_calls(r: dict):
    """The calls of the first assistant turn that has any, and everything said before it."""
    said = []
    for m in r["messages"]:
        if m.get("tool_calls"):
            return m["tool_calls"], said
        said.append(m.get("content") or "")
    return [], said


def invented(r: dict) -> list[tuple[str, str, object]]:
    calls, said = first_calls(r)
    defs = {}
    for t in r["tools"]:
        f = t.get("function", t)
        defs[f["name"]] = f.get("parameters") or {}
    said_f = fold(" ".join(said))
    out = []
    for c in calls:
        p = defs.get(c["name"], {})
        args = c["arguments"] if isinstance(c["arguments"], dict) else json.loads(c["arguments"])
        text = said_f + " " + fold(json.dumps(p.get("properties", {}), ensure_ascii=False))
        words = {w[:4] for w in text.split() if len(w) >= 3}
        for k in p.get("required") or []:
            vals = list(leaves(args.get(k)))
            if vals and not any(grounded(v, text, words) for v in vals):
                out.append((c["name"], k, args[k]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/train.jsonl")
    ap.add_argument("--out", type=Path, default=Path("outputs/tool_audit.jsonl"))
    a = ap.parse_args()
    act, n, bad, rows = defaultdict(Counter), Counter(), Counter(), []
    for line in open(a.data, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("tools"):
            continue
        system = "system prompt" if r["messages"][0]["role"] == "system" else "no system prompt"
        turns = [m for m in r["messages"] if m["role"] == "assistant"]
        kind = "calls at once" if turns[0].get("tool_calls") else (
            "text first, calls later" if any(m.get("tool_calls") for m in turns) else "never calls")
        act[f"{r['source']}, {system}"][kind] += 1
        if kind != "never calls":
            n[r["source"], kind] += 1
            if inv := invented(r):
                bad[r["source"], kind] += 1
                rows.append({"id": r["id"], "source": r["source"], "kind": kind, "invented": inv})
    for k, v in act.items():
        print(k, dict(v))
    for k in n:
        print(f"{k[0]}, {k[1]}: a required value of the first call is not in the conversation: {bad[k]}/{n[k]} = {bad[k] / n[k]:.1%}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
