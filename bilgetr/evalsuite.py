"""Evaluation tasks and scoring (no model code, so everything here is unit-testable).

Tasks
  arc, hellaswag, piqa  multiple choice. The model is asked for the letter only; the prediction is the
                        choice letter with the highest next-token logit, so no answer parsing is needed.
  gsm8k                 greedy generation; the number after the last "Cevap:" (else the last number).
  tools                 greedy generation against reference calls. The items come from the validation
                        split of a set Sezgi was trained on: IN-DISTRIBUTION for Sezgi, so this task
                        must not be used to claim an advantage over other models.
  tooltr                our own Turkish tool-calling test (eval/tooltr), scored in bilgetr/tooltr.py.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from . import tooltr
from .chat_format import parse_tool_calls, render_system

LETTERS = "ABCDEFGH"
MC_TASKS = ("arc", "hellaswag", "piqa")
TASKS = MC_TASKS + ("gsm8k", "tools", "tooltr")
MAX_NEW = {"gsm8k": 512, "tools": 512, "tooltr": 512}


def _mc_prompt(intro: str, question: str, choices: list[str]) -> str:
    lines = "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(choices))
    return f"{intro}\n\n{question}\n\n{lines}\n\nYalnızca doğru seçeneğin harfini yaz."


def load_task(task: str, root: Path, n: int | None = None, seed: int = 0) -> list[dict]:
    """Items as {id, messages, gold, ...}. The order is a fixed shuffle, so a smaller n is a prefix of a larger one."""
    root, items = Path(root), []
    if task == "arc":
        for r in json.load(open(root / "ARC-Challenge-TR" / "ARC-Challenge-TR.json", encoding="utf-8")):
            ch = r["choices translated"]
            items.append({"id": r["id"], "n_choices": len(ch["text"]), "gold": ch["label"].index(r["answerKey"]),
                          "prompt": _mc_prompt("Aşağıdaki soruyu yanıtla.", r["question translated"], ch["text"])})
    elif task == "hellaswag":
        for r in json.load(open(root / "Hellaswag-TR" / "HellaSwag-TR.json", encoding="utf-8")):
            items.append({"id": r["id"], "n_choices": len(r["choices"]), "gold": [c["label"] for c in r["choices"]].index(r["answer"]),
                          "prompt": _mc_prompt("Aşağıdaki metnin en uygun devamını seç.", r["question"],
                                               [c["text"] for c in r["choices"]])})
    elif task == "piqa":
        with open(root / "PIQA-TR" / "data" / "validation.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                items.append({"id": f"piqa-val-{i}", "n_choices": 2, "gold": int(r["label"]),
                              "prompt": _mc_prompt("Aşağıdaki amaç için en uygun çözümü seç.", r["goal_tr"],
                                                   [r["sol1_tr"], r["sol2_tr"]])})
    elif task == "gsm8k":
        data = json.load(open(root / "GSM8K-TR" / "test_translated.json", encoding="utf-8"))["data"]
        for i, r in enumerate(data):
            items.append({"id": f"gsm8k-test-{i}", "gold": str(r["gold_answer"]),
                          "prompt": f"{r['question translated']}\n\nAdım adım çöz. Son satıra yalnızca "
                                    "\"Cevap: <sayı>\" yaz."})
    elif task == "tools":
        with open(root / "tools_val.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                msgs = r["messages"]
                k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
                system = msgs[0]["content"] if msgs[0]["role"] == "system" else None
                turns = [m for m in msgs[:k] if m["role"] != "system"]
                # the tool section goes into an ordinary system turn: the same text for every model
                items.append({"id": r["id"], "gold": msgs[k].get("tool_calls") or [],
                              "messages": [{"role": "system", "content": render_system(system, r["tools"])}, *turns]})
    elif task == "tooltr":
        items = tooltr.load(root / "tooltr")
    else:
        raise ValueError(task)
    for it in items:
        it.setdefault("messages", [{"role": "user", "content": it.pop("prompt", "")}])
    if len({it["id"] for it in items}) != len(items):
        raise ValueError(f"{task}: duplicate item ids")
    random.Random(seed).shuffle(items)
    return items[:n] if n else items


_NUM = re.compile(r"-?\d+(?:[.,]\d+)*")


def to_number(s: str) -> float | None:
    """'1.250' / '1,250' -> 1250 (three-digit groups are thousands), '3,5' / '3.5' -> 3.5."""
    s = s.strip()
    if re.fullmatch(r"-?[1-9]\d{0,2}([.,]\d{3})+", s):
        return float(re.sub(r"[.,]", "", s))
    if "," in s and "." in s:  # the last separator is the decimal one
        dec = max(s.rfind(","), s.rfind("."))
        s = re.sub(r"[.,]", "", s[:dec]) + "." + s[dec + 1:]
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def extract_answer(text: str) -> float | None:
    tail = re.split(r"cevap\s*:", text, flags=re.I)
    if len(tail) > 1 and (m := _NUM.search(tail[-1])):
        return to_number(m.group())
    nums = _NUM.findall(text)
    return to_number(nums[-1]) if nums else None


def _canon(x):
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in sorted(x.items())}
    if isinstance(x, list):
        return [_canon(v) for v in x]
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    return x


def _key(call: dict) -> str:
    return json.dumps([call.get("name"), _canon(call.get("arguments"))], ensure_ascii=False, sort_keys=True)


def score_generation(task: str, gold, text: str) -> dict:
    if task == "gsm8k":
        pred, g = extract_answer(text), to_number(gold)
        return {"pred": pred, "correct": pred is not None and g is not None and abs(pred - g) < 1e-6}
    if task == "tooltr":
        return tooltr.score(gold, text)
    calls = parse_tool_calls(text)
    names, want = [c["name"] for c in calls], [c["name"] for c in gold]
    return {"n_calls": len(calls), "n_gold": len(gold), "valid_json": bool(calls) and None not in names,
            "names_match": sorted(map(str, names)) == sorted(want), "extra_calls": max(0, len(calls) - len(gold)),
            "correct": sorted(map(_key, calls)) == sorted(map(_key, gold))}
