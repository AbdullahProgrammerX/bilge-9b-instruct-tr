"""Let one model answer the Turkish skill test (eval/sezgitest, log 030), resumable after a lost session.

Every compared model runs with the same settings: NF4 4-bit, greedy decoding, repetition_penalty 1.0, no system prompt, at most
1,024 new tokens. In questions with several messages the model sees its own earlier answers. The automatic checks run here as
well; "python" and "sql" execute code written by the model, so use a machine that may be thrown away (Colab, Kaggle).

  python scripts/run_sezgitest.py --model BILGEM-AI/Bilge-9B-base --adapter sezgi-v01 --tag sezgi-v01 --out results
  python scripts/run_sezgitest.py --out results --summary
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from bilgetr.sezgitest import cap, check  # noqa: E402
from evaluate import build_prompt, load_model, read_jsonl  # noqa: E402

LOCK = "06f94f25f8330c7ce5cf02a6c20cdd821e883196497519d575be42f25d4e6b2f"  # approved by the author on 2026-12-13, before any model had answered
MAX_NEW = 1024


def load_items(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    if hashlib.sha256(text.encode()).hexdigest() != LOCK:
        sys.exit(f"{path} is not the locked question set")
    return [json.loads(line) for line in text.split("\n")]


def conversation(item: dict, answers: list[str]) -> list[dict]:
    """The messages up to the next question; the model's own answers stay in the conversation."""
    msgs = []
    for question, answer in zip(item["turlar"], [*answers, None]):
        msgs.append({"role": "user", "content": question})
        if answer is not None:
            msgs.append({"role": "assistant", "content": answer})
    return msgs


def answer_all(items: list[dict], done: dict[str, dict], generate, size: int, save) -> None:
    """All first messages, then all second ones, ... An item is saved when its last message is answered.

    `generate` maps conversations to [(text, stopped), ...]. Similar lengths go together, so there is little padding."""
    answers: dict[str, list[tuple[str, bool]]] = {it["id"]: [] for it in items if it["id"] not in done}
    for turn in range(max(len(it["turlar"]) for it in items)):
        todo = [it for it in items if it["id"] in answers and len(it["turlar"]) > turn]
        talks = {it["id"]: conversation(it, [a for a, _ in answers[it["id"]]]) for it in todo}
        todo.sort(key=lambda it: (sum(len(m["content"]) for m in talks[it["id"]]), it["id"]))
        t0 = time.time()
        for b in range(0, len(todo), size):
            batch = todo[b:b + size]
            for it, got in zip(batch, generate([talks[it["id"]] for it in batch])):
                answers[it["id"]].append(got)
                if len(it["turlar"]) == turn + 1:
                    texts = [a for a, _ in answers[it["id"]]]
                    results = check(it, texts[-1], texts[:-1])
                    save({"id": it["id"], "cevaplar": texts, "bitti": [s for _, s in answers[it["id"]]], "kontrol": results, "tavan": cap(results)})
            print(f"  message {turn + 1}: {b + len(batch)}/{len(todo)}  {(time.time() - t0) / (b + len(batch)):.1f} s/item", flush=True)


def summarize(out: Path, items: list[dict]) -> None:
    """Only what the program can measure; the score itself needs the judge."""
    group = {it["id"]: it["grup"] for it in items}
    for f in sorted(out.glob("*/sezgitest.jsonl")):
        rows = read_jsonl(f)
        checks = Counter((k, ok) for r in rows for k, ok in r["kontrol"].items())
        ok, n = sum(v for (_, good), v in checks.items() if good), sum(checks.values())
        print(f"{f.parent.name}: {len(rows)}/{len(items)} answered | finished by itself {sum(all(r['bitti']) for r in rows)} | "
              f"empty {sum(not a.strip() for r in rows for a in r['cevaplar'])} | checks passed {ok}/{n}")
        full = Counter(group[r["id"]] for r in rows if r["kontrol"] and all(r["kontrol"].values()))
        total = Counter(group[r["id"]] for r in rows if r["kontrol"])
        print("   all checks of a question passed:", ", ".join(f"{g} {full[g]}/{total[g]}" for g in total))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag")
    ap.add_argument("--items", type=Path, default=ROOT / "eval/sezgitest/items.jsonl")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-quant", action="store_true", help="plain weights (CPU smoke tests)")
    ap.add_argument("--limit", type=int, help="only every k-th question, about this many (smoke tests)")
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    items = load_items(a.items)
    if a.summary:
        return summarize(a.out, items)
    if a.limit:
        items = items[::max(1, len(items) // a.limit)]
    import torch
    import transformers
    tok, model, info = load_model(a.model, a.adapter, a.no_quant)
    d = a.out / a.tag
    d.mkdir(parents=True, exist_ok=True)
    config = {**info, "questions_sha256": LOCK, "decoding": "greedy, repetition_penalty 1.0", "max_new": a.max_new, "batch": a.batch, "system_prompt": None}
    cf = d / "config.json"
    if cf.exists() and (old := json.loads(cf.read_text(encoding="utf-8"))["settings"]) != config:
        sys.exit(f"{d} was produced with other settings; use another --tag.\nold: {old}\nnew: {config}")
    cf.write_text(json.dumps({"settings": config, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                              "transformers": transformers.__version__, "torch": torch.__version__}, indent=1), encoding="utf-8")
    stop = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id} - {None})

    def generate(talks: list[list[dict]]) -> list[tuple[str, bool]]:
        enc = tok([build_prompt(tok, t, info["template"]) for t in talks], return_tensors="pt", padding=True, add_special_tokens=False,
                  return_token_type_ids=False).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, use_cache=True, repetition_penalty=1.0, temperature=None,
                                 top_p=None, top_k=None, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        out = []
        for g in gen[:, enc["input_ids"].shape[1]:].tolist():
            end = next((i for i, t in enumerate(g) if t in stop), None)
            out.append((tok.decode(g[:end], skip_special_tokens=False).strip(), end is not None))
        return out

    path = d / "sezgitest.jsonl"
    kept = read_jsonl(path)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")  # drops a half-written last line

    def save(row: dict) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[{a.tag}] {len(items)} questions, {len(kept)} already done", flush=True)
    answer_all(items, {r["id"]: r for r in kept}, generate, a.batch, save)
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
