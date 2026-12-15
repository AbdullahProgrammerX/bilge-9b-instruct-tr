"""Third preference round: balanced tool pairs only (log 039).

The second run (v03b, step 176) is better than v0.2 in every group except two: it asks for a missing value less often (12 of 51
held-out prompts, v0.2: 19) and calls a tool where none is needed a little more often (29 of 35, v0.2: 32). The round before had
fixed the opposite error with call pairs alone, and pushed the model past the middle. So this round:

- continues step 176, which is also the reference: every group it already does well stays where it is unless a pair moves it;
- uses only tool pairs, no pairs of the other groups;
- has as many pairs that move towards calling as pairs that move away from it.

Pairs that move away from calling: step 176's WRONG answers to the training prompts of "missing value" and "no tool needed"
(the rejected side) against a right answer of v0.2 to the same prompt (chosen; the one closest in length). Pairs that move
towards calling: its wrong answers to "complete request" prompts the same way, then, until both sides are equal, the call pairs
of the second round (step 111 asked although the request was complete). The away side also takes the first round's pairs of the
same two groups (v0.2 made the same errors). Where v0.2 has no right unhelped answer to a "missing value" prompt, a helped one may
be chosen, as in the first round. "unsure" answers are never used. No held-out prompt.

  python scripts/tool_pairs.py --answers outputs/kaggle_v03_tools/tools/part1/answers.jsonl outputs/kaggle_v03_tools/tools/part2/answers.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from fix_pairs import HELPED, rows, rows_of

ROOT = Path(__file__).resolve().parents[1]
AWAY = ("tool_ask", "tool_none")
TOWARDS = "tool_call"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, nargs="+", required=True, help="answers of step 176 (select_save.py)")
    ap.add_argument("--first", type=Path, default=ROOT / "data/pref", help="scored v0.2 answers and the held-out pairs")
    ap.add_argument("--second", type=Path, default=ROOT / "data/pref_fix/pairs.jsonl", help="pairs of the second round")
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/pref/prompts.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data/pref_tools")
    ap.add_argument("--seed", type=int, default=40)
    a = ap.parse_args()
    prompts = {p["id"]: p for p in rows(a.prompts)}
    scored = {s["id"]: s for s in rows(a.first / "scored.jsonl")}
    held = {s["id"] for s in scored.values() if s["held_out"]}
    seen, pairs = Counter(), []
    for r in rows_of(a.answers):
        g = r["group"]
        assert r["id"] not in held, f"held-out prompt {r['id']} among the answers"
        seen[f"{g} {r['verdict']}: {r['reason']}"] += 1
        if r["verdict"] != "wrong":
            continue
        right = [x["text"] for x in scored[r["id"]]["answers"] if x["verdict"] == "right" and x["k"] < HELPED]
        if not right and g == "tool_ask":  # as in the first round, a helped answer may be the chosen side (context distillation)
            right = [x["text"] for x in scored[r["id"]]["answers"] if x["verdict"] == "right"]
            seen[f"{g}: chosen is a helped answer"] += bool(right)
        if not right:
            seen[f"{g}: no right v0.2 answer"] += 1
            continue
        chosen = min(right, key=lambda t: abs(len(t) - len(r["text"])))
        pairs.append({"id": r["id"], "group": g, "chosen": chosen, "rejected": r["text"], "origin": "v02-vs-v03b",
                      "messages": prompts[r["id"]]["messages"], "tools": prompts[r["id"]]["tools"]})
    away = [p for p in pairs if p["group"] in AWAY]
    towards = [p for p in pairs if p["group"] == TOWARDS]
    used = {p["id"] for p in pairs}
    first = rows(a.first / "pairs.jsonl")
    away += [p for p in first if p["group"] in AWAY and p["id"] not in used]  # the same error, v0.2's answers, already checked
    used |= {p["id"] for p in away}
    extra = [p for p in rows(a.second) if p["origin"] == "v02-vs-v03" and p["group"] == TOWARDS and p["id"] not in used]
    rng = random.Random(a.seed)
    rng.shuffle(extra)
    need = max(0, len(away) - len(towards))
    assert need <= len(extra), f"{need} more call pairs needed, only {len(extra)} available"
    towards += extra[:need]
    if len(towards) > len(away):  # more call errors than ask errors: the other direction is filled from the first round
        rng.shuffle(towards)
        towards = towards[:len(away)]
    allp = away + towards
    assert not ({p["id"] for p in allp} & held)
    rng.shuffle(allp)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pairs.jsonl").write_bytes("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in allp).encode())
    val = [p for p in rows(a.first / "val_pairs.jsonl") if p["group"] in (*AWAY, TOWARDS)]
    (a.out / "val_pairs.jsonl").write_bytes("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in val).encode())
    report = {"step176_answers": dict(sorted(seen.items())),
              "pairs": {"away_from_calling": dict(Counter(f"{p['group']} {p['origin']}" for p in away)),
                        "towards_calling": dict(Counter(f"{p['group']} {p['origin']}" for p in towards))},
              "pairs_total": len(allp), "held_out_pairs": len(val),
              "mean_characters": {k: {"chosen": round(sum(len(p["chosen"]) for p in s) / max(1, len(s))),
                                      "rejected": round(sum(len(p["rejected"]) for p in s) / max(1, len(s)))}
                                  for k, s in (("away", away), ("towards", towards))}}
    (ROOT / "docs/data_pref_tool_pairs.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
