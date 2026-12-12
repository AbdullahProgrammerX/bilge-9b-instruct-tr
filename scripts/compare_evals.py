"""Paired comparison of evaluated models: same items, so test the items on which two models disagree.

Prints per task the accuracy difference, its 95 % interval (paired, normal approximation) and the exact
McNemar p value. Also prints answer-letter shares, the majority-letter baseline and GSM8K details.

  python scripts/compare_evals.py outputs/colab_main/results --out docs/runs/colab_main/comparison.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bilgetr.evalsuite import LETTERS, MC_TASKS, extract_answer, to_number  # noqa: E402


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided p value for b vs c discordant items."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(x: list[bool], y: list[bool]) -> dict:
    n, b, c = len(x), sum(p and not q for p, q in zip(x, y)), sum(q and not p for p, q in zip(x, y))
    d = (b - c) / n
    se = math.sqrt(max(0.0, (b + c) / n - d * d) / n)
    return {"n": n, "only_first": b, "only_second": c, "diff": d, "ci95": [d - 1.96 * se, d + 1.96 * se],
            "p": mcnemar(b, c)}


def first_answer(text: str) -> float | None:
    """The number after the FIRST 'Cevap:', for models that keep writing after their answer."""
    m = re.search(r"cevap\s*:\D{0,10}?(-?\d+(?:[.,]\d+)*)", text, flags=re.I)
    return to_number(m.group(1)) if m else extract_answer(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    tags = sorted(p.name for p in args.results.iterdir() if p.is_dir())
    out = {}
    for task in (*MC_TASKS, "gsm8k"):
        runs = {t: {r["id"]: r for r in map(json.loads, open(args.results / t / f"{task}.jsonl", encoding="utf-8"))}
                for t in tags}
        ids = sorted(set.intersection(*(set(r) for r in runs.values())))
        assert all(len(r) == len(ids) for r in runs.values()), f"{task}: the models saw different items"
        ok = {t: [runs[t][i]["correct"] for i in ids] for t in tags}
        res = {"n": len(ids), "accuracy": {t: sum(v) / len(ids) for t, v in ok.items()}}
        if task in MC_TASKS:
            gold = Counter(LETTERS[runs[tags[0]][i]["gold"]] for i in ids)
            res["majority_letter"] = max(gold.values()) / len(ids)
            res["gold_letters"] = dict(sorted(gold.items()))
            res["predicted_letters"] = {t: dict(sorted(Counter(LETTERS[r["pred"]] for r in runs[t].values()).items()))
                                        for t in tags}
        else:
            res["stopped"] = {t: sum(r["stopped"] for r in runs[t].values()) / len(ids) for t in tags}
            res["accuracy_when_stopped"] = {
                t: sum(r["correct"] for r in runs[t].values() if r["stopped"])
                / max(1, sum(r["stopped"] for r in runs[t].values())) for t in tags}
            first = {t: [first_answer(runs[t][i]["output"]) == to_number(str(runs[t][i]["gold"])) for i in ids]
                     for t in tags}
            res["accuracy_first_answer"] = {t: sum(v) / len(ids) for t, v in first.items()}
            res["pairs_first_answer"] = {f"{a} - {b}": paired(first[a], first[b])
                                         for a, b in itertools.combinations(tags, 2)}
        res["pairs"] = {f"{a} - {b}": paired(ok[a], ok[b]) for a, b in itertools.combinations(tags, 2)}
        out[task] = res
        print(f"\n== {task}  n={len(ids)}")
        for key, v in res.items():
            if key.startswith("pairs"):
                for name, p in v.items():
                    print(f"  {key:<19}{name:<26}{p['diff']:+.1%}  [{p['ci95'][0]:+.1%}, {p['ci95'][1]:+.1%}]  "
                          f"{p['only_first']}:{p['only_second']}  p={p['p']:.2g}")
            elif key != "n":
                print(f"  {key}: " + (f"{v:.1%}" if isinstance(v, float) else ", ".join(
                    f"{k} {x:.1%}" if isinstance(x, float) else f"{k} {x}" for k, x in v.items())))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
