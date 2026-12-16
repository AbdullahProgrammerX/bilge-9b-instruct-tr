"""Sezgi v0.3 against v0.2 and Kivilcim on the same items, and the release criteria written before the tests (log 039).

  python scripts/compare_v03.py --out docs/runs/v03_main/comparison.json

Criteria: the tool test and ARC, HellaSwag, PIQA and GSM8K are not significantly below v0.2 (paired test, p < 0.05
and lower), and the checkable part of the skill test passes at least v0.2's count.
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
BENCH = {"sezgi-v03": RUNS / "v03_main/t4", "sezgi-v02": RUNS / "v02_main/t4", "kivilcim": RUNS / "kivilcim/t4"}
SKILL = ("sezgi-v03", "sezgi-v02", "kivilcim")
GATED = (*MC_TASKS, "gsm8k", "tooltr")


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def compare(a: dict, b: dict) -> dict:
    assert a.keys() == b.keys(), "the models saw different items"
    return paired([a[i] for i in a], [b[i] for i in a])


def significantly_below(result: dict, alpha: float = 0.05) -> bool:
    """True when the first model of a paired comparison is lower and the difference is significant."""
    return result["diff"] < 0 and result["p"] < alpha


def criteria(out: dict) -> dict:
    """Apply the release criteria to the comparison, item by item, and give the verdict."""
    checks = {}
    for task in GATED:
        r = out["benchmarks"][task]["sezgi-v03 vs sezgi-v02"]
        checks[task] = {"diff": r["diff"], "p": r["p"], "ok": not significantly_below(r)}
    v03, v02 = (int(out["skill_test"]["passed"][m].split("/")[0]) for m in ("sezgi-v03", "sezgi-v02"))
    checks["skill_test"] = {"v03": v03, "v02": v02, "ok": v03 >= v02}
    return {"checks": checks, "release": all(c["ok"] for c in checks.values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = {"benchmarks": {}, "tools": {}, "skill_test": {}}
    for task in GATED:
        runs = {m: load(d / f"{task}.jsonl") for m, d in BENCH.items()}
        ok = {m: {i: r["correct"] for i, r in rows.items()} for m, rows in runs.items()}
        out["benchmarks"][task] = {"accuracy": {m: sum(v.values()) / len(v) for m, v in ok.items()},
                                   "sezgi-v03 vs sezgi-v02": compare(ok["sezgi-v03"], ok["sezgi-v02"]),
                                   "sezgi-v03 vs kivilcim": compare(ok["sezgi-v03"], ok["kivilcim"])}
        if task == "tooltr":
            for m, rows in runs.items():
                out["tools"][m] = {c: "{}/{}".format(sum(r["correct"] for r in rows.values() if r["cat"] == c),
                                                     sum(r["cat"] == c for r in rows.values())) for c in CATEGORIES}
                out["tools"][m]["pairs"] = "{}/{}".format(*pair_accuracy(list(rows.values())))
    runs = {m: load(RUNS / "sezgitest" / m / "sezgitest.jsonl") for m in SKILL}
    ok = {m: {i: all(r["kontrol"].values()) for i, r in rows.items() if r["kontrol"]} for m, rows in runs.items()}
    out["skill_test"] = {"passed": {m: f"{sum(v.values())}/{len(v)}" for m, v in ok.items()},
                         "unfinished": {m: sum(not all(r["bitti"]) for r in rows.values()) for m, rows in runs.items()},
                         "sezgi-v03 vs sezgi-v02": compare(ok["sezgi-v03"], ok["sezgi-v02"]),
                         "sezgi-v03 vs kivilcim": compare(ok["sezgi-v03"], ok["kivilcim"])}
    out["release_criteria"] = criteria(out)
    text = json.dumps(out, ensure_ascii=False, indent=1)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
