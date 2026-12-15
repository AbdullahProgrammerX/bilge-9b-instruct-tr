"""Choose the v0.3 save by its answers, not by its loss (log 039).

Every compared model (v0.2 and the saves of the preference training) answers the held-out preference prompts greedily, loaded the
one way all models of this project are tested (scripts/evaluate.py: nf4 on a T4). score_pref.verdict sorts each answer into right,
wrong or unsure; the summary also shows how long the answers to open questions and to rules that ask for length are, because
preference training can teach "shorter is better".

  python scripts/select_save.py --model $MODEL --adapter step-74 --tag step-74 --prompts heldout.jsonl --out /kaggle/working/select
  python scripts/select_save.py --out /kaggle/working/select --prompts heldout.jsonl --summary
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from score_pref import verdict  # noqa: E402

MAX_NEW = 1024


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:  # a half-written last line
            break
    return rows


def long_rule(p: dict) -> bool:
    """A rule that asks for length: at least 50 words, or several paragraphs or list items."""
    c = p.get("check") or {}
    return (isinstance(c.get("kelime"), list) and c["kelime"][0] >= 50) or c.get("paragraf", 0) >= 3 or c.get("madde", 0) >= 5


def summarize(out: Path, prompts: dict[str, dict]) -> None:
    tags = sorted(d.name for d in out.iterdir() if (d / "answers.jsonl").exists())
    groups = sorted({p["group"] for p in prompts.values()})
    res = {}
    for t in tags:
        rows = read_jsonl(out / t / "answers.jsonl")
        by = defaultdict(Counter)
        for r in rows:
            by[r["group"]][r["verdict"]] += 1
        size = lambda f: [len(r["text"]) for r in rows if f(prompts[r["id"]])]  # noqa: E731
        opn, lng = size(lambda p: p["group"] == "open"), size(long_rule)
        res[t] = {"answers": len(rows), "right": sum(c["right"] for c in by.values()), "unfinished": sum(not r["done"] for r in rows),
                  "loops": sum(r["reason"] == "repeats itself" for r in rows),
                  "open_mean_chars": round(sum(opn) / max(1, len(opn))), "long_rule_mean_chars": round(sum(lng) / max(1, len(lng))),
                  "groups": {g: dict(by[g]) for g in groups}}
    print(f"{'group':<11}" + "".join(f"{t:>16}" for t in tags))
    for g in groups:
        n = sum(1 for p in prompts.values() if p["group"] == g)
        print(f"{g:<11}" + "".join(f"{res[t]['groups'][g].get('right', 0):>9}/{n:<3} W{res[t]['groups'][g].get('wrong', 0):<2}" for t in tags))
    for k in ("right", "answers", "unfinished", "loops", "open_mean_chars", "long_rule_mean_chars"):
        print(f"{k:<11}" + "".join(f"{res[t][k]:>16}" for t in tags))
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--adapter")
    ap.add_argument("--tag")
    ap.add_argument("--prompts", type=Path, required=True, help="held-out preference prompts (messages, tools, group, check)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--part", default="1/1", help="k/n: only every n-th prompt from the k-th on, to share the prompts between GPUs")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    prompts = {p["id"]: p for p in map(json.loads, a.prompts.read_text(encoding="utf-8").splitlines())}
    if a.summary:
        return summarize(a.out, prompts)
    k, n = map(int, a.part.split("/"))
    prompts = {i: p for j, (i, p) in enumerate(sorted(prompts.items())) if j % n == k - 1}
    import torch
    from bilgetr.chat_format import render_text
    from evaluate import load_model
    tok, model, info = load_model(a.model, a.adapter)
    d = a.out / a.tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({**info, "decoding": "greedy, repetition_penalty 1.0", "max_new": MAX_NEW, "batch": a.batch,
                                               "gpu": torch.cuda.get_device_name(0)}, indent=1), encoding="utf-8")
    path = d / "answers.jsonl"
    kept = read_jsonl(path)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    done = {r["id"] for r in kept}
    stop = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id} - {None})
    assert info["template"] == "chatml", "only Sezgi adapters are compared here"
    text_of = lambda p: render_text(p["messages"], p["tools"], add_generation_prompt=True)  # noqa: E731  as in gen_pref.py
    todo = sorted((p for i, p in prompts.items() if i not in done), key=lambda p: len(text_of(p)))  # similar lengths share a batch
    print(f"[{a.tag}] {len(prompts)} prompts, {len(done)} already done", flush=True)
    t0 = time.time()
    for b in range(0, len(todo), a.batch):
        batch = todo[b:b + a.batch]
        enc = tok([text_of(p) for p in batch], return_tensors="pt", padding=True, add_special_tokens=False, return_token_type_ids=False).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, use_cache=True, repetition_penalty=1.0, temperature=None,
                                 top_p=None, top_k=None, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        rows = []
        for p, g in zip(batch, gen[:, enc["input_ids"].shape[1]:].tolist()):
            end = next((i for i, t in enumerate(g) if t in stop), None)
            text = tok.decode(g[:end], skip_special_tokens=False).strip()
            v, why = verdict(p, text, end is not None)
            rows.append({"id": p["id"], "group": p["group"], "verdict": v, "reason": why, "done": end is not None, "text": text})
        with path.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        n = b + len(batch)
        if n == len(todo) or (b // a.batch) % 5 == 0:
            print(f"  {n}/{len(todo)}  {(time.time() - t0) / n:.1f} s/item", flush=True)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
