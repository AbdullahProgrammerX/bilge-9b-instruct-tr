"""Remove training records that overlap with the evaluation benchmarks.

Benchmarks (official BILGEM releases, the ones behind the Bilge-9B-base model card scores):
  ARC-Challenge-TR (test), GSM8K-TR (test), HellaSwag-TR (validation), PIQA-TR (train few-shot + validation).

Method (in the spirit of the GPT-3 / Llama contamination checks):
  - Text is normalized: Turkish-aware lowercasing, punctuation removed, whitespace tokens.
  - Every eval text field (question, each choice, solution; Turkish and English) is indexed.
    * fields with >= 13 words: all their 13-grams
    * fields with 8-12 words: the whole field as one n-gram
    * fields with < 8 words are too generic to be evidence ("Kan grubu") and are skipped.
  - A training record is contaminated if any message contains one of those n-grams.
  - Canary GUIDs of the benchmarks are also searched for verbatim.

Usage:
  python scripts/decontaminate.py --data data/processed --report docs/decontamination_v0.1.json
Writes {train,val}.jsonl in place (originals kept as *.pre_decontam.jsonl).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

EVAL = Path("data/raw/eval")
CANARIES = ["067778db-dead-430d-90ac-f9fe5a8782b8", "23f7c697-a2b4-48e7-9798-4f27d28c5e7e",
            "5ce678a9-ae2a-4d04-b94e-deb3572b457d", "d6e57070-2301-41a5-89ee-5ac1b7fe35ac"]
LONG_N, MIN_N = 13, 8
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def norm_tokens(text: str) -> list[str]:
    text = text.replace("I", "ı").replace("İ", "i").lower()
    return _PUNCT.sub(" ", text).split()


def eval_fields() -> dict[str, list[tuple[str, str]]]:
    """benchmark -> list of (item_id, text)."""
    out: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for r in json.load(open(EVAL / "ARC-Challenge-TR" / "ARC-Challenge-TR.json", encoding="utf-8")):
        texts = [r["question"], r.get("question translated", "")]
        texts += r["choices"]["text"] + (r.get("choices translated") or {}).get("text", [])
        out["arc_tr"] += [(r["id"], t) for t in texts if t]
    g = json.load(open(EVAL / "GSM8K-TR" / "test_translated.json", encoding="utf-8"))
    for i, r in enumerate(g["data"]):
        for k in ("question", "answer", "question translated", "answer translated"):
            if r.get(k):
                out["gsm8k_tr"].append((f"gsm8k-test-{i}", r[k]))
    for r in json.load(open(EVAL / "Hellaswag-TR" / "HellaSwag-TR.json", encoding="utf-8")):
        out["hellaswag_tr"].append((r["id"], r["question"]))
        out["hellaswag_tr"] += [(r["id"], c["text"]) for c in r["choices"]]
    for split in ("train", "validation"):
        with open(EVAL / "PIQA-TR" / "data" / f"{split}.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                for k in ("goal", "sol1", "sol2", "goal_tr", "sol1_tr", "sol2_tr"):
                    if r.get(k):
                        out["piqa_tr"].append((f"piqa-{split}-{i}", r[k]))
    return out


def build_index(fields):
    index: dict[int, dict[tuple, set]] = collections.defaultdict(lambda: collections.defaultdict(set))
    skipped = collections.Counter()
    for bench, items in fields.items():
        for item_id, text in items:
            toks = norm_tokens(text)
            if len(toks) >= LONG_N:
                for i in range(len(toks) - LONG_N + 1):
                    index[LONG_N][tuple(toks[i:i + LONG_N])].add((bench, item_id))
            elif len(toks) >= MIN_N:
                index[len(toks)][tuple(toks)].add((bench, item_id))
            else:
                skipped[bench] += 1
    return index, skipped


def build_prefixes(index) -> set:
    """First-8-token prefixes of every indexed n-gram: one set lookup per position as a pre-filter."""
    return {key[:MIN_N] for table in index.values() for key in table}


def record_hits(rec, index, prefixes) -> set:
    hits = set()
    for m in rec["messages"]:
        text = m.get("content") or ""
        if any(c in text for c in CANARIES):
            hits.add(("canary", "guid"))
        toks = norm_tokens(text)
        for i in range(len(toks) - MIN_N + 1):
            if tuple(toks[i:i + MIN_N]) not in prefixes:
                continue
            for n, table in index.items():
                key = tuple(toks[i:i + n])
                if len(key) == n and key in table:
                    hits |= table[key]
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--report", default="docs/decontamination_v0.1.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    fields = eval_fields()
    index, skipped = build_index(fields)
    prefixes = build_prefixes(index)
    print({n: len(t) for n, t in index.items()}, "short fields skipped:", dict(skipped))

    report = {"method": f"{LONG_N}-gram (fields >= {LONG_N} words) or full-field match (fields "
                        f"{MIN_N}-{LONG_N - 1} words), Turkish-aware normalization; canary GUIDs",
              "eval_fields": {b: len(v) for b, v in fields.items()},
              "short_fields_skipped": dict(skipped), "splits": {}}
    data = Path(args.data)
    for split in ("train", "val"):
        path = data / f"{split}.jsonl"
        recs = [json.loads(line) for line in path.open(encoding="utf-8")]
        kept, removed = [], []
        by_bench = collections.Counter()
        by_source = collections.Counter()
        items = collections.defaultdict(set)
        for rec in recs:
            hits = record_hits(rec, index, prefixes)
            if hits:
                removed.append({"id": rec["id"], "hits": sorted({f"{b}:{i}" for b, i in hits})[:10]})
                for b, i in hits:
                    items[b].add(i)
                for b in {b for b, _ in hits}:
                    by_bench[b] += 1
                by_source[rec["source"]] += 1
            else:
                kept.append(rec)
        report["splits"][split] = {
            "records": len(recs), "removed": len(removed),
            "removed_by_benchmark": dict(by_bench), "removed_by_source": dict(by_source),
            "distinct_eval_items_hit": {b: len(v) for b, v in items.items()},
            "removed_records": removed,
        }
        print(split, len(recs), "->", len(kept), dict(by_bench), dict(by_source))
        if not args.dry_run and removed:
            path.replace(data / f"{split}.pre_decontam.jsonl")
            with path.open("w", encoding="utf-8") as f:
                for rec in kept:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
