"""Validation loss and next-token accuracy per data source, for Bilge-9B-base and for the trained adapter (log 033).

Trainer reports one loss over 400 validation rows. This measures all of them, row by row, so the report can show in which kind
of data the model improved. Both models are loaded as in scripts/evaluate.py (NF4).

  python scripts/measure_val.py --model BILGEM-AI/Bilge-9B-base --adapter run/adapter --data data --out olcum
  python scripts/measure_val.py --model <tokenizer> --data data/v02g_train --profile docs/data_v02_profile.json   # CPU, training data
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bilgetr.chat_format import tokenize_conversation  # noqa: E402

BIN = 128


def profile(tok, path: Path) -> dict:
    """Rows, tokens and trained tokens per source, and how many rows fall in each length bin."""
    src: dict = defaultdict(lambda: {"rows": 0, "tokens": 0, "trained": 0})
    bins: dict = defaultdict(int)
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        ex = tokenize_conversation(tok, r["messages"], r.get("tools"), max_len=2048)
        s, n = src[r["source"]], len(ex["input_ids"])
        s["rows"] += 1
        s["tokens"] += n
        s["trained"] += sum(x != -100 for x in ex["labels"])
        bins[n // BIN * BIN] += 1
    return {"sources": dict(src), "bin": BIN, "lengths": {str(k): bins[k] for k in sorted(bins)}}


def measure(tok, model, rows: list[dict]) -> list[dict]:
    import torch
    out = []
    for i, r in enumerate(rows):
        ex = tokenize_conversation(tok, r["messages"], r.get("tools"), max_len=2048)
        ids = torch.tensor([ex["input_ids"]], device=model.device)
        target = torch.tensor(ex["labels"][1:], device=model.device)
        keep = (target != -100).nonzero().squeeze(-1)
        if not keep.numel():
            continue
        with torch.inference_mode():
            logits = model(input_ids=ids, logits_to_keep=keep, use_cache=False).logits[0].float()
        loss = torch.nn.functional.cross_entropy(logits, target[keep], reduction="sum").item()
        out.append({"i": i, "source": r["source"], "tools": bool(r.get("tools")), "n": keep.numel(), "loss": loss,
                    "hit": int((logits.argmax(-1) == target[keep]).sum())})
        if i % 200 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tag", default="sezgi-v02")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-quant", action="store_true")
    ap.add_argument("--profile", type=Path)
    a = ap.parse_args()
    if a.profile:
        from transformers import AutoTokenizer
        a.profile.write_text(json.dumps(profile(AutoTokenizer.from_pretrained(a.model), a.data / "train.jsonl"), indent=1) + "\n", encoding="utf-8")
        return
    from evaluate import load_model
    rows = [json.loads(x) for x in (a.data / "val.jsonl").open(encoding="utf-8")][:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    for tag, adapter in (("bilge-base", None), (a.tag, a.adapter)):
        f = a.out / f"val_{tag}.json"
        if f.exists():
            print(f"[{tag}] val already measured")
            continue
        tok, model, info = load_model(a.model, adapter, a.no_quant)
        print(f"[{tag}] val: {len(rows)} rows", flush=True)
        f.write_text(json.dumps({"settings": info, "rows": measure(tok, model, rows)}), encoding="utf-8")
        del model
        gc.collect()


if __name__ == "__main__":
    main()
