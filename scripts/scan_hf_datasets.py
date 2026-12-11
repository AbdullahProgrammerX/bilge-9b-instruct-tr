"""Scan Hugging Face for candidate Turkish instruction/chat and function-calling datasets.

For each dataset: license (from card metadata), downloads, likes, size category,
and provenance red flags found in the dataset card text (mentions of closed models
or of translated/generated data). Output: a CSV for manual review.

Usage:
  python scripts/scan_hf_datasets.py --out eval/results/dataset_scan.csv
"""

import argparse
import csv
import re

from huggingface_hub import HfApi, DatasetCard

SEARCHES = [
    # (filter kwargs, search term)
    ({"language": "tr"}, "instruct"),
    ({"language": "tr"}, "instruction"),
    ({"language": "tr"}, "chat"),
    ({"language": "tr"}, "alpaca"),
    ({"language": "tr"}, "sft"),
    ({"language": "tr"}, "conversation"),
    ({"language": "tr"}, "function"),
    ({"language": "tr"}, "tool"),
    ({"language": "tr"}, None),
    ({}, "turkish instruct"),
    ({}, "turkish-instruct"),
    ({}, "turkish chat"),
    ({}, "function calling"),
    ({}, "function-calling"),
    ({}, "tool calling"),
]

FLAGS = {
    "closed_model": r"\b(gpt-?3\.5|gpt-?4o?|gpt4|chatgpt|openai|claude|anthropic|gemini|bard|palm)\b",
    "open_model": r"\b(llama|mistral|mixtral|qwen|gemma|deepseek|nemotron)\b",
    "translated": r"\b(translat\w*|çevir\w*|tercüme)\b",
    "synthetic": r"\b(synthetic|generated|sentetik|üretil\w*)\b",
    "alpaca": r"\balpaca\b",
}


def card_flags(repo_id):
    try:
        text = DatasetCard.load(repo_id).text.lower()
    except Exception:
        return {k: "?" for k in FLAGS}, ""
    out = {}
    for k, pat in FLAGS.items():
        hits = sorted(set(m.group(0) for m in re.finditer(pat, text)))
        out[k] = ";".join(hits[:6])
    return out, text[:0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-search", type=int, default=60)
    ap.add_argument("--min-downloads", type=int, default=20)
    args = ap.parse_args()

    api = HfApi()
    seen = {}
    for filt, term in SEARCHES:
        for d in api.list_datasets(search=term, sort="downloads", limit=args.per_search, full=True, **filt):
            if d.id in seen or (d.downloads or 0) < args.min_downloads:
                continue
            tags = d.tags or []
            lic = ";".join(t.split(":", 1)[1] for t in tags if t.startswith("license:")) or "UNSPECIFIED"
            langs = ";".join(t.split(":", 1)[1] for t in tags if t.startswith("language:"))
            size = ";".join(t.split(":", 1)[1] for t in tags if t.startswith("size_categories:"))
            seen[d.id] = {
                "id": d.id, "license": lic, "languages": langs, "size": size,
                "downloads": d.downloads or 0, "likes": d.likes or 0,
                "gated": bool(getattr(d, "gated", False)), "search": term or "lang=tr",
            }

    rows = sorted(seen.values(), key=lambda r: -r["downloads"])
    for r in rows:
        flags, _ = card_flags(r["id"])
        r.update(flags)

    fields = ["id", "license", "languages", "size", "downloads", "likes", "gated", "search", *FLAGS]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} datasets -> {args.out}")


if __name__ == "__main__":
    main()
