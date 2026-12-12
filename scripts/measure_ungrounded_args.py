"""Measure how many reference tool-call arguments cannot be found in the conversation before the call.

A leaf value (string or number; booleans and null are ignored) is "grounded" if it occurs, after
Turkish-aware lowercasing and punctuation removal, in any earlier turn or in the tool definitions
(descriptions, enums, defaults). This is a lexical proxy: a correct inference ("Londra" -> "GB",
"2. bölüm" -> 2 is found, "yarın" -> a date is not) counts as ungrounded, so the numbers are upper bounds
on invented arguments, and the printed examples have to be read.

  python scripts/measure_ungrounded_args.py --data data/processed/train.jsonl
"""
import argparse
import collections
import json
import random
import re


def norm(s: str) -> str:
    s = str(s).replace("I", "ı").replace("İ", "i").lower()
    return " " + " ".join(re.sub(r"[^\w]+", " ", s).split()) + " "


def leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v)
    elif isinstance(x, (int, float, str)) and not isinstance(x, bool) and norm(x).strip():
        yield x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/train.jsonl")
    ap.add_argument("--examples", type=int, default=12)
    args = ap.parse_args()
    c, ex = collections.defaultdict(collections.Counter), collections.defaultdict(list)
    for line in open(args.data, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("tools"):
            continue
        src, ctx = r["source"], norm(json.dumps(r["tools"], ensure_ascii=False))
        bad_conv = has_call = False
        for m in r["messages"]:
            for call in m.get("tool_calls") or []:
                has_call = True
                vals = list(leaves(call["arguments"]))
                miss = [v for v in vals if norm(v) not in ctx]
                c[src]["calls"] += 1
                c[src]["values"] += len(vals)
                c[src]["values_ungrounded"] += len(miss)
                c[src]["calls_ungrounded"] += bool(miss)
                c[src]["calls_mostly_ungrounded"] += len(miss) * 2 > len(vals)
                bad_conv |= bool(miss)
                if miss:
                    ex[src].append((r["id"], r["messages"], call, miss))
            ctx += norm(json.dumps([m.get("content"), m.get("tool_calls")], ensure_ascii=False).replace("\\n", " "))
        c[src]["convs"] += has_call
        c[src]["convs_ungrounded"] += bad_conv
    for s, k in c.items():
        print(f"{s}: conversations {k['convs_ungrounded']}/{k['convs']} = {k['convs_ungrounded'] / k['convs']:.0%}; "
              f"calls {k['calls_ungrounded']}/{k['calls']} = {k['calls_ungrounded'] / k['calls']:.0%}; "
              f"mostly ungrounded calls {k['calls_mostly_ungrounded'] / k['calls']:.0%}; "
              f"values {k['values_ungrounded'] / k['values']:.0%}")
    random.seed(0)
    for s in ex:
        for i, msgs, call, miss in random.sample(ex[s], min(args.examples, len(ex[s]))):
            users = [m["content"] for m in msgs if m["role"] == "user"]
            print(f"\n[{s}] {i}\n  USER: {' || '.join(users)[:420]}\n  CALL: {json.dumps(call, ensure_ascii=False)[:300]}\n  MISSING: {miss[:8]}")


if __name__ == "__main__":
    main()
