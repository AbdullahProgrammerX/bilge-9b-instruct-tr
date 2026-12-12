"""Scores of the Turkish tool-calling test per category and paired comparison of the models (log 023).

  python scripts/compare_tooltr.py docs/runs/tooltr --out docs/runs/tooltr/comparison.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bilgetr.tooltr import CATEGORIES, pair_accuracy  # noqa: E402
from scripts.compare_evals import paired  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    runs = {f.parent.name: {r["id"]: r for r in map(json.loads, open(f, encoding="utf-8"))}
            for f in sorted(a.results.glob("*/tooltr.jsonl"))}
    ids = sorted(next(iter(runs.values())))
    assert all(sorted(r) == ids for r in runs.values()), "the models saw different items"
    kind = {i: runs[next(iter(runs))][i]["cat"] for i in ids}
    groups = {"all": ids, **{c: [i for i in ids if kind[i] == c] for c in CATEGORIES},
              # ordinary questions, requests no tool can do; a value supplied later, an answer from a tool result
              **{s: [i for i in ids if i.endswith("-" + s)] for s in ("chat", "unavailable", "supplied", "answered")}}
    out = {"correct": {}, "tried_call": {}, "stopped": {}, "pairs_both_right": {}, "paired": {}}
    for t, r in runs.items():
        out["correct"][t] = {g: f"{sum(r[i]['correct'] for i in v)}/{len(v)}" for g, v in groups.items()}
        out["tried_call"][t] = {g: sum(r[i]["tried_call"] for i in v) for g, v in groups.items()}
        out["stopped"][t] = sum(r[i]["stopped"] for i in ids)
        out["pairs_both_right"][t] = "{}/{}".format(*pair_accuracy(list(r.values())))
        print(t, "correct", out["correct"][t], "\n   calls", out["tried_call"][t], "\n   stopped", out["stopped"][t],
              "pairs", out["pairs_both_right"][t])
    for x, y in itertools.combinations(runs, 2):
        res = {g: paired([runs[x][i]["correct"] for i in v], [runs[y][i]["correct"] for i in v]) for g, v in groups.items()}
        out["paired"][f"{x} - {y}"] = res
        print(x, "-", y, {g: f"{p['diff']:+.1%} p={p['p']:.2g}" for g, p in res.items()})
    if a.out:
        a.out.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
