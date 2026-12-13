"""Evaluate one model on the Turkish benchmarks, resumable after a lost session.

Every compared model must run with the same settings: NF4 4-bit, greedy decoding, repetition_penalty 1.0.
Each answer is appended to <out>/<tag>/<task>.jsonl; a restart skips the finished items. The run
settings are stored in <out>/<tag>/config.json, and a restart with other settings is refused.

  python scripts/evaluate.py --model BILGEM-AI/Bilge-9B-base --adapter sezgi-v01 --tag sezgi-v01 \
      --data eval_data --out results --limit 8
  python scripts/evaluate.py --out results --summary
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bilgetr import tooltr  # noqa: E402
from bilgetr.chat_format import render_text  # noqa: E402
from bilgetr.evalsuite import LETTERS, MAX_NEW, MC_TASKS, TASKS, load_task, score_generation  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    """Finished items. A half-written last line (killed session) is dropped."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def wilson(k: int, n: int) -> tuple[float, float]:
    """95 % confidence interval of a proportion."""
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / (1 + z * z / n)), (mid + half) / (1 + z * z / n)


def summarize(out: Path) -> None:
    print(f"{'model':<14}{'task':<11}{'n':>5}{'correct':>9}  {'95% CI':<15}{'notes'}")
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        for task in TASKS:
            rows = read_jsonl(d / f"{task}.jsonl")
            if not rows:
                continue
            n, k = len(rows), sum(r["correct"] for r in rows)
            lo, hi = wilson(k, n)
            if task in MC_TASKS:
                note = f"letter is top token {sum(r['letter_top1'] for r in rows) / n:.0%}"
            else:
                note = f"stopped {sum(r['stopped'] for r in rows) / n:.0%}"
                if task == "tools":
                    note += (f", right tools {sum(r['names_match'] for r in rows) / n:.0%}, "
                             f"extra calls in {sum(r['extra_calls'] > 0 for r in rows)}/{n}")
            if task == "tooltr":
                good, pairs = tooltr.pair_accuracy(rows)
                cats = [(c, [r for r in rows if r["cat"] == c]) for c in tooltr.CATEGORIES]
                note += f", pairs {good}/{pairs}, " + ", ".join(
                    f"{c} {sum(r['correct'] for r in rs)}/{len(rs)}" for c, rs in cats if rs)
                called = [r for r in rows if "format_ok" in r and r["tried_call"]]
                if called:
                    note += f", format ok in {sum(r['format_ok'] for r in called)}/{len(called)} calls"
            print(f"{d.name:<14}{task:<11}{n:>5}{k / n:>9.1%}  {f'{lo:.0%}-{hi:.0%}':<15}{note}")


def load_model(name: str, adapter: str | None = None, no_quant: bool = False):
    """(tokenizer, model, settings to record): the one way every compared model is loaded."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cuda = torch.cuda.is_available()
    if not cuda and not no_quant:
        sys.exit("No GPU. In Colab: Runtime > Change runtime type > T4 GPU.")
    device = "cuda:0" if cuda else "cpu"
    dtype = torch.float16 if cuda else torch.float32
    t0 = time.time()
    revision = None
    if not Path(name).exists():  # pin and record the exact Hub version
        from huggingface_hub import HfApi
        revision = HfApi().model_info(name).sha
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    tok.padding_side = "left"
    kw = {} if no_quant else {"quantization_config": BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)}
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, device_map={"": device},
                                                 attn_implementation="sdpa", **kw)
    adapter_sha = None
    if adapter:
        from peft import PeftModel
        from bilgetr import tool_tokens
        model = PeftModel.from_pretrained(model, adapter)
        if not tool_tokens.load_into(model, adapter):
            sys.exit(f"{adapter} has no {tool_tokens.FILENAME}")
        adapter_sha = hashlib.sha256((Path(adapter) / "adapter_model.safetensors").read_bytes()).hexdigest()[:16]
    model.eval()
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    # a published chat template is used as published; Bilge-9B-base and Sezgi use our plain ChatML
    template = "own" if tok.chat_template and not adapter else "chatml"
    return tok, model, {"model": name, "revision": revision, "adapter_sha256": adapter_sha, "template": template,
                        "quant": "none" if no_quant else "nf4-double", "compute_dtype": str(dtype)}


def build_prompt(tok, messages: list[dict], template: str) -> str:
    if template == "own":
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return render_text(messages, add_generation_prompt=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag")
    ap.add_argument("--data", default="data/raw/eval", help="benchmark folder (plus tools_val.jsonl)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS), choices=TASKS)
    ap.add_argument("--limit", nargs="*", default=[], metavar="N|TASK=N",
                    help="items per task (a prefix of a fixed shuffle), e.g. 8 or gsm8k=400")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-quant", action="store_true", help="plain weights (CPU smoke tests)")
    ap.add_argument("--summary", action="store_true", help="only print the result table")
    args = ap.parse_args()
    out = Path(args.out)
    if args.summary:
        return summarize(out)
    if not (args.model and args.tag):
        ap.error("--model and --tag are required")

    limit = {}
    for x in args.limit:
        task, _, n = x.rpartition("=")
        limit.update({task: int(n)} if task else dict.fromkeys(TASKS, int(n)))
    if set(limit) - set(TASKS):
        ap.error(f"unknown task in --limit: {sorted(set(limit) - set(TASKS))}")
    d = out / args.tag
    left = [t for t in args.tasks if {it["id"] for it in load_task(t, args.data, limit.get(t))}
            - {r["id"] for r in read_jsonl(d / f"{t}.jsonl")}]
    if not left:
        return print(f"[{args.tag}] all items already done")

    import torch
    import transformers

    tok, model, info = load_model(args.model, args.adapter, args.no_quant)
    cuda, device, revision, template = torch.cuda.is_available(), model.device, info["revision"], info["template"]
    config = {**info,
              "decoding": "greedy, repetition_penalty 1.0", "max_new": MAX_NEW, "batch": args.batch}
    d.mkdir(parents=True, exist_ok=True)
    cf = d / "config.json"
    if cf.exists():
        old = json.loads(cf.read_text(encoding="utf-8"))["settings"]
        if old["revision"] is None:  # written before revisions were recorded
            old["revision"] = revision
        old["max_new"] = {**config["max_new"], **old["max_new"]}  # tasks added to the suite later
        if old != config:
            sys.exit(f"{d} was produced with other settings; use another --tag.\nold: {old}\nnew: {config}")
    cf.write_text(json.dumps({"settings": config, "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
                              "transformers": transformers.__version__, "torch": torch.__version__}, indent=1),
                  encoding="utf-8")

    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    stop_ids = sorted({im_end, tok.eos_token_id} - {None})
    letter_ids = []
    for c in LETTERS:
        ids = tok(c, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, f"{c!r} is not a single token"
        letter_ids.append(ids[0])

    for task in left:
        items = load_task(task, args.data, limit.get(task))
        path = d / f"{task}.jsonl"
        kept = read_jsonl(path)
        if kept:  # rewrite, so that a half-written last line cannot corrupt the next append
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        done = {r["id"] for r in kept}
        todo = [it for it in items if it["id"] not in done]
        print(f"[{args.tag}] {task}: {len(items)} items, {len(items) - len(todo)} already done", flush=True)
        t0 = time.time()
        for b in range(0, len(todo), args.batch):
            batch = todo[b:b + args.batch]
            enc = tok([build_prompt(tok, it["messages"], template) for it in batch], return_tensors="pt",
                      padding=True, add_special_tokens=False, return_token_type_ids=False).to(device)
            rows = []
            with torch.inference_mode():
                if task in MC_TASKS:
                    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
                    logits = model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1].float()
                    for it, lg in zip(batch, logits):
                        pred = int(lg[letter_ids[:it["n_choices"]]].argmax())
                        rows.append({"id": it["id"], "gold": it["gold"], "pred": pred, "correct": pred == it["gold"],
                                     "letter_top1": int(lg.argmax()) in letter_ids[:it["n_choices"]]})
                else:
                    gen = model.generate(**enc, max_new_tokens=MAX_NEW[task], do_sample=False, use_cache=True,
                                         repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                                         eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
                    for it, g in zip(batch, gen[:, enc["input_ids"].shape[1]:].tolist()):
                        end = next((i for i, t in enumerate(g) if t in stop_ids), None)
                        text = tok.decode(g[:end], skip_special_tokens=False)
                        rows.append({"id": it["id"], "gold": it["gold"], **score_generation(task, it["gold"], text),
                                     "stopped": end is not None, "output": text})
            with open(path, "a", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            n = b + len(batch)
            if n == len(todo) or (b // args.batch) % 10 == 0:
                print(f"  {n}/{len(todo)}  {(time.time() - t0) / n:.2f} s/item", flush=True)
    if cuda:
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
