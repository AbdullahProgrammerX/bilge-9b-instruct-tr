"""Kivilcim-Bilge (the new Mert-Bilge) against v0.2 and against its own older version, same items (log 037).

  python scripts/compare_rival.py --out docs/runs/kivilcim/comparison.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bilgetr.evalsuite import MC_TASKS  # noqa: E402
from bilgetr.tooltr import CATEGORIES, pair_accuracy  # noqa: E402
from scripts.compare_evals import paired  # noqa: E402

RUNS = ROOT / "docs/runs"


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def compare(a: dict, b: dict) -> dict:
    assert a.keys() == b.keys(), "the models saw different items"
    return paired([a[i] for i in a], [b[i] for i in a])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = {"benchmarks": {}, "letter_first": {}, "tools": {}, "skill_test": {}}
    for task in (*MC_TASKS, "gsm8k", "tooltr"):
        old = RUNS / ("tooltr" if task == "tooltr" else "colab_main") / "mert-bilge"
        runs = {"kivilcim": load(RUNS / "kivilcim/t4" / f"{task}.jsonl"),
                "sezgi-v02": load(RUNS / "v02_main/t4" / f"{task}.jsonl"), "mert-bilge-old": load(old / f"{task}.jsonl")}
        ok = {m: {i: r["correct"] for i, r in rows.items()} for m, rows in runs.items()}
        out["benchmarks"][task] = {"accuracy": {m: sum(v.values()) / len(v) for m, v in ok.items()},
                                   **{f"kivilcim vs {m}": compare(ok["kivilcim"], ok[m]) for m in list(ok)[1:]}}
        if task in MC_TASKS:  # where v0.2 wants to start its answer with a letter, and where it does not
            for first in (True, False):
                ids = [i for i, r in runs["sezgi-v02"].items() if r["letter_top1"] == first]
                out["letter_first"][f"{task}, v0.2 letter first: {first}"] = {
                    "items": len(ids), **{m: sum(ok[m][i] for i in ids) / len(ids) for m in ("sezgi-v02", "kivilcim")}}
        if task == "tooltr":
            for m, rows in runs.items():
                out["tools"][m] = {c: "{}/{}".format(sum(r["correct"] for r in rows.values() if r["cat"] == c),
                                                     sum(r["cat"] == c for r in rows.values())) for c in CATEGORIES}
                out["tools"][m]["pairs"] = "{}/{}".format(*pair_accuracy(list(rows.values())))
    runs = {m: load(RUNS / "sezgitest" / m / "sezgitest.jsonl")
            for m in ("kivilcim", "bilge-base", "sezgi-v01", "sezgi-v02", "mert-bilge")}
    ok = {m: {i: all(r["kontrol"].values()) for i, r in rows.items() if r["kontrol"]} for m, rows in runs.items()}
    out["skill_test"] = {"passed": {m: f"{sum(v.values())}/{len(v)}" for m, v in ok.items()},
                         "unfinished": {m: sum(not all(r["bitti"]) for r in rows.values()) for m, rows in runs.items()},
                         **{f"kivilcim vs {m}": compare(ok["kivilcim"], ok[m]) for m in list(ok)[1:]}}
    text = json.dumps(out, ensure_ascii=False, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
