"""Measure (never remove) near-duplicate conversations in the training pool.

Each conversation without its system turn is a set of word 5-grams. MinHash LSH (16 bands x 4 rows)
proposes pairs; the exact Jaccard similarity is then computed. For every row we keep its highest
similarity to an EARLIER row, so counts are an upper bound on what a greedy dedup would drop.

  python scripts/measure_duplicates.py --data data/processed/train.jsonl --out outputs/duplicates.json
"""
from __future__ import annotations

import argparse
import json
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BANDS, ROWS, BUCKET_CAP = 16, 4, 50


def text_of(row: dict) -> str:
    return " ".join(json.dumps({k: v for k, v in m.items() if k != "role" and v}, ensure_ascii=False)
                    for m in row["messages"] if m["role"] != "system")


def shingles(text: str, n: int = 5) -> np.ndarray:
    w = re.findall(r"\w+", text.lower())
    grams = (" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1)))
    return np.unique(np.fromiter((zlib.crc32(g.encode()) for g in grams), dtype=np.uint64))


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = len(np.intersect1d(a, b, assume_unique=True))
    return inter / (len(a) + len(b) - inter)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/train.jsonl")
    ap.add_argument("--out", default="outputs/duplicates.json")
    args = ap.parse_args()
    rng = np.random.default_rng(42)
    p = np.uint64(4294967311)  # prime just above 2^32
    a = rng.integers(1, 2**31, (BANDS * ROWS, 1), dtype=np.uint64)
    b = rng.integers(0, 2**31, (BANDS * ROWS, 1), dtype=np.uint64)
    buckets, sets, sources, best, capped = defaultdict(list), [], [], [], 0
    for i, line in enumerate(open(args.data, encoding="utf-8")):
        row = json.loads(line)
        s = shingles(text_of(row))
        sig = ((a * s[None, :] + b) % p).min(axis=1).reshape(BANDS, ROWS)
        cand = set()
        for k in range(BANDS):
            bucket = buckets[(k, sig[k].tobytes())]
            cand.update(bucket)
            if len(bucket) < BUCKET_CAP:
                bucket.append(i)
            else:
                capped += 1
        j, sim = max(((c, jaccard(s, sets[c])) for c in cand), key=lambda x: x[1], default=(-1, 0.0))
        sets.append(s), sources.append(row["source"]), best.append((sim, i, j))
    report = {"rows": len(sets), "rows_per_source": Counter(sources), "bucket_cap_hits": capped, "thresholds": {}}
    for t in (1.0, 0.95, 0.9, 0.8, 0.7):
        hit = [i for sim, i, _ in best if sim >= t]
        report["thresholds"][str(t)] = {"rows": len(hit), "by_source": Counter(sources[i] for i in hit)}
    report["pairs"] = [{"sim": round(s, 4), "row": i, "earlier_row": j} for s, i, j in best if s >= 0.7]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "pairs"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
