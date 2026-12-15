"""Second, iterative round of preference pairs (log 039).

After the first round the save at step 111 no longer called tools when every value was given (12 of 49 held-out prompts, v0.2: 42)
and lost a little in maths. It answered the training prompts of these two groups (scripts/select_save.py on Kaggle); where its answer
is WRONG, it becomes the rejected side of a new pair and a right answer of v0.2 to the same prompt the chosen side: the one closest in
length, so that length is not what the pair teaches. "unsure" answers are never used. The new pairs are added to the pairs of the first
round; the held-out pairs stay the same, and no held-out prompt may appear among the new ones.

  python scripts/fix_pairs.py --answers outputs/kaggle_v03_fix/fix/part1/answers.jsonl outputs/kaggle_v03_fix/fix/part2/answers.jsonl --out data/pref_fix
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPED = 100


def rows(f: Path) -> list[dict]:
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, nargs="+", required=True, help="answers of the v0.3 save (select_save.py)")
    ap.add_argument("--first", type=Path, default=ROOT / "data/pref", help="first round: pairs, held-out pairs, scored v0.2 answers")
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/pref/prompts.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data/pref_fix")
    a = ap.parse_args()
    prompts = {p["id"]: p for p in rows(a.prompts)}
    scored = {s["id"]: s for s in rows(a.first / "scored.jsonl")}
    held = {s["id"] for s in scored.values() if s["held_out"]}
    new, seen = rows_of(a.answers), Counter()
    pairs = []
    for r in new:
        g = r["group"]
        seen[(g, r["verdict"])] += 1
        if r["verdict"] != "wrong":
            continue
        assert r["id"] not in held, f"held-out prompt {r['id']} among the new answers"
        right = [x["text"] for x in scored[r["id"]]["answers"] if x["verdict"] == "right" and x["k"] < HELPED]
        if not right:
            seen[(g, "no right v0.2 answer")] += 1
            continue
        chosen = min(right, key=lambda t: abs(len(t) - len(r["text"])))
        pairs.append({"id": r["id"], "group": g, "chosen": chosen, "rejected": r["text"], "origin": "v02-vs-v03",
                      "messages": prompts[r["id"]]["messages"], "tools": prompts[r["id"]]["tools"]})
    old = rows(a.first / "pairs.jsonl")
    allp = old + pairs
    random.Random(39).shuffle(allp)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pairs.jsonl").write_bytes("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in allp).encode())
    (a.out / "val_pairs.jsonl").write_bytes((a.first / "val_pairs.jsonl").read_bytes())
    by = Counter(x["group"] for x in pairs)
    report = {"v03_answers": {f"{g} {v}": n for (g, v), n in sorted(seen.items())}, "new_pairs": dict(by), "first_round_pairs": len(old),
              "pairs_total": len(allp), "held_out_pairs": len(rows(a.out / "val_pairs.jsonl")),
              "mean_characters": {g: {"chosen": round(sum(len(x["chosen"]) for x in pairs if x["group"] == g) / n),
                                      "rejected": round(sum(len(x["rejected"]) for x in pairs if x["group"] == g) / n)} for g, n in by.items()}}
    (ROOT / "docs/data_pref_fix_pairs.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


def rows_of(files: list[Path]) -> list[dict]:
    out = [r for f in files for r in rows(f)]
    assert len({r["id"] for r in out}) == len(out), "a prompt was answered twice"
    return out


if __name__ == "__main__":
    main()
