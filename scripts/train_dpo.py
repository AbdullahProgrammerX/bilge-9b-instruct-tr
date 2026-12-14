"""Preference training (DPO) that continues the v0.2 adapter with pairs of its own right and wrong answers (log 039).

loss = -log sigmoid(beta * ((chosen - rejected) now - (chosen - rejected) of v0.2)) + sft_weight * mean NLL of the chosen answer

Against damage and overfitting: the reference is v0.2 itself, so every step away from it has a price; the small NLL term keeps
the right answers likely (plain DPO can lower both); no dropout, so the first step starts exactly at the reference; the held-out
pairs are measured at every save; every save stays, and the best one is chosen by answers to held-out prompts, not by this loss.
Started again after a lost session, it continues from the newest save (state-N: optimizer, schedule, reference values) and
refuses to do so with other pairs or settings. Nothing is random after the batch plan, so the result is the same run.

  python scripts/train_dpo.py --model $MODEL --adapter v02/adapter --data data/pref --out run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from bilgetr import tool_tokens  # noqa: E402
from bilgetr.chat_format import render_text  # noqa: E402


def encode(tok, row: dict, max_len: int) -> dict | None:
    """Token ids of both conversations; the answer is the raw text of the model plus the end mark."""
    prompt = tok(render_text(row["messages"], row["tools"], add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    end = [tok.convert_tokens_to_ids("<|im_end|>")]
    both = [prompt + tok(row[k], add_special_tokens=False)["input_ids"] + end for k in ("chosen", "rejected")]
    if max(map(len, both)) > max_len:
        return None
    return {"id": row["id"], "group": row["group"], "start": len(prompt), "chosen": both[0], "rejected": both[1]}


def batches(items: list[dict], size: int, seed: int | None) -> list[list[dict]]:
    """Similar lengths together; with a seed, the order of the batches is shuffled."""
    order = sorted(items, key=lambda x: max(len(x["chosen"]), len(x["rejected"])))
    out = [order[i:i + size] for i in range(0, len(order), size)]
    if seed is not None:
        random.Random(seed).shuffle(out)
    return out


def answer_logps(model, batch: list[dict], device, pad: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """(sum of the log-probabilities, number of tokens) of the answers: first all chosen ones, then all rejected ones."""
    seqs = [(x[k], x["start"]) for k in ("chosen", "rejected") for x in batch]
    n = max(len(s) for s, _ in seqs)
    ids = torch.tensor([s + [pad] * (n - len(s)) for s, _ in seqs], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s, _ in seqs], device=device)
    target = torch.tensor([[st - 1 <= j < len(s) - 1 for j in range(n - 1)] for s, st in seqs], device=device)
    keep = target.any(0).nonzero().squeeze(-1)  # logits only where an answer is predicted (144k vocabulary)
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep, use_cache=False).logits
    want, use = ids[:, 1:][:, keep], target[:, keep]
    lp = -F.cross_entropy(logits.float().flatten(0, 1), want.flatten(), reduction="none").view(want.shape)
    return (lp * use).sum(-1), use.sum(-1)


def dpo_loss(lp, count, ref, beta: float, sft: float):
    """lp, ref: chosen then rejected. Returns (loss, reward margins)."""
    c, r = lp.chunk(2)
    rc, rr = ref.chunk(2)
    margin = beta * ((c - rc) - (r - rr))
    return (-F.logsigmoid(margin) - sft * c / count.chunk(2)[0]).mean(), margin.detach()


def save_state(out: Path, step: int, data: dict) -> None:
    """Written under another name first, so that a folder called state-N is always complete. Only the newest one stays."""
    tmp = out / "state.tmp"
    tmp.mkdir(exist_ok=True)
    torch.save(data, tmp / "state.pt")
    tmp.rename(out / f"state-{step}")
    for d in out.glob("state-*"):
        if d.name != f"state-{step}":
            shutil.rmtree(d, ignore_errors=True)


def newest_state(out: Path) -> tuple[int, dict | None]:
    steps = sorted(int(d.name.split("-")[1]) for d in out.glob("state-*") if (d / "state.pt").exists() and (out / f"step-{d.name.split('-')[1]}").exists())
    return (steps[-1], torch.load(out / f"state-{steps[-1]}/state.pt", map_location="cpu", weights_only=True)) if steps else (0, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BILGEM-AI/Bilge-9B-base")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", type=Path, required=True, help="folder with pairs.jsonl and val_pairs.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-weight", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=2, help="pairs per micro-batch")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--saves", type=int, default=4, help="evenly spread over the run")
    ap.add_argument("--max-steps", type=int, default=0, help="short trial; the schedule covers only these steps")
    ap.add_argument("--first", type=int, default=0, help="only the first N pairs (the file is shuffled)")
    ap.add_argument("--base", choices=["full", "4bit"], default="full")
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if (a.out / "summary.json").exists():
        sys.exit(f"{a.out} already holds a finished run")
    done, state = newest_state(a.out)
    run = {k: str(v) for k, v in vars(a).items() if k not in ("out", "model", "adapter", "data")}
    run |= {f: hashlib.sha256((a.data / f"{f}.jsonl").read_bytes()).hexdigest() for f in ("pairs", "val_pairs")}
    run["adapter"] = hashlib.sha256((Path(a.adapter) / "adapter_model.safetensors").read_bytes()).hexdigest()
    if state and state["run"] != run:
        sys.exit(f"{a.out} belongs to a run with other pairs or settings: {[k for k in run if run[k] != state['run'].get(k)]}")
    torch.manual_seed(a.seed)
    dev, dtype = "cuda" if torch.cuda.is_available() else "cpu", getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(a.model)
    read = lambda f: [x for x in (encode(tok, json.loads(line), a.max_len) for line in open(a.data / f, encoding="utf-8")) if x]  # noqa: E731
    train, val = read("pairs.jsonl"), read("val_pairs.jsonl")
    if {x["id"] for x in train} & {x["id"] for x in val}:
        sys.exit("a held-out prompt is in the training pairs")
    train = train[:a.first] if a.first else train
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype) if a.base == "4bit" else None
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, quantization_config=quant, device_map={"": dev}, attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    start = a.out / f"step-{done}" if state else a.adapter
    cfg = LoraConfig.from_pretrained(start)
    cfg.lora_dropout, cfg.inference_mode = 0.0, False
    model = PeftModel.from_pretrained(model, start, config=cfg, is_trainable=True)
    if not tool_tokens.load_into(model, start, trainable=True):
        sys.exit("the adapter has no tool-token rows")
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    cast = lambda: torch.autocast(dev, dtype=dtype, enabled=dev == "cuda")  # noqa: E731

    def measure(items: list[dict]) -> list[float]:
        model.eval()
        out = {}
        with torch.no_grad(), cast():
            for b in batches(items, a.batch, None):
                lp, _ = answer_logps(model, b, dev)
                for j, x in enumerate(b):
                    out[id(x)] = (lp[j].item(), lp[j + len(b)].item())
        for x in items:
            x["now"] = out[id(x)]
        model.train()

    t0 = time.time()
    if state:
        for x, ref in zip(train + val, state["ref"], strict=True):
            x["ref"] = tuple(ref)
        print(f"continues after step {done}", flush=True)
    else:
        measure(train + val)
        for x in train + val:
            x["ref"] = x["now"]
        print(f"{len(train)} pairs, {len(val)} held out; reference measured in {(time.time() - t0) / 60:.1f} min", flush=True)
    measured = time.time() - t0
    plan = [b for e in range(a.epochs) for b in batches(train, a.batch, a.seed + e)]
    steps = min(a.max_steps or math.inf, math.ceil(len(plan) / a.grad_accum))
    marks = {round(steps * (i + 1) / a.saves) for i in range(a.saves)}
    warm = max(1, round(0.1 * steps))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    a.out.mkdir(parents=True, exist_ok=True)
    history, before = (state["history"], state["seconds"]) if state else ([], 0.0)
    if state:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])

    def evaluate(step: int) -> dict:
        measure(val)
        by = defaultdict(list)
        for x in val:
            c, r, rc, rr = *x["now"], *x["ref"]
            by[x["group"]].append((a.beta * ((c - rc) - (r - rr)), c - rc, r - rr))
        rows = [m for v in by.values() for m in v]
        mean = lambda v, i: sum(m[i] for m in v) / max(1, len(v))  # noqa: E731
        return {"step": step, "held_out_loss": sum(math.log1p(math.exp(-m[0])) for m in rows) / max(1, len(rows)),
                "held_out_improved": sum(m[0] > 0 for m in rows) / max(1, len(rows)), "chosen_change": mean(rows, 1), "rejected_change": mean(rows, 2),
                "improved_by_group": {g: round(sum(m[0] > 0 for m in v) / len(v), 3) for g, v in sorted(by.items())}}

    def save(step: int) -> None:
        d = a.out / f"step-{step}"
        model.save_pretrained(d)
        tool_tokens.save(model, d)
        history.append(evaluate(step))
        (a.out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        save_state(a.out, step, {"run": run, "opt": opt.state_dict(), "sched": sched.state_dict(), "ref": [list(x["ref"]) for x in train + val],
                                 "history": history, "seconds": before + time.time() - t0})
        print("SAVED", json.dumps(history[-1], ensure_ascii=False), flush=True)

    t1, seen, step_seconds = time.time(), 0, []
    for step in range(done + 1, steps + 1):
        t_step = time.time()
        group = plan[(step - 1) * a.grad_accum:step * a.grad_accum]
        pairs = sum(map(len, group))
        total, won = 0.0, 0
        for b in group:
            ref = torch.tensor([x["ref"][0] for x in b] + [x["ref"][1] for x in b], device=dev)
            with cast():
                lp, count = answer_logps(model, b, dev)
            loss, margin = dpo_loss(lp, count, ref, a.beta, a.sft_weight)
            (loss * len(b) / pairs).backward()
            total, won = total + loss.item() * len(b) / pairs, won + int((margin > 0).sum())
            seen += sum(len(x["chosen"]) + len(x["rejected"]) for x in b)
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not (math.isfinite(total) and math.isfinite(norm)):
            sys.exit(f"step {step}: loss {total}, gradient {norm}; stopped before anything is saved")
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        s = time.time() - t1
        if step % 5 == 0 or step == 1:
            print(f"step {step}/{steps} loss {total:.4f} improved {won}/{pairs} grad {norm:.2f} {seen / s:.0f} tokens/s, {s / (step - done) * (steps - step) / 60:.0f} min left", flush=True)
        step_seconds.append(time.time() - t_step)
        if step in marks:
            save(step)
    out = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "pairs": len(train), "held_out_pairs": len(val), "steps": steps,
           "pairs_sha256": hashlib.sha256((a.data / "pairs.jsonl").read_bytes()).hexdigest(), "hours": round((before + time.time() - t0) / 3600, 3),
           "pairs_measured_per_sec": None if state else round((len(train) + len(val)) / measured, 3),
           "sec_per_step": round(sum(step_seconds[1:]) / len(step_seconds[1:]), 3) if len(step_seconds) > 1 else None,
           "max_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None, "history": history}
    (a.out / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("DONE", json.dumps({k: out[k] for k in ("pairs", "steps", "hours", "max_gpu_mem_gb")}), flush=True)


if __name__ == "__main__":
    main()
