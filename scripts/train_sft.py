"""QLoRA SFT of Bilge-9B-base on a single 16 GB GPU (Kaggle T4).

Plain transformers + PEFT + bitsandbytes (no Unsloth), so it works with transformers>=5,
which Bilge requires. The chat format comes from bilgetr/chat_format.py.

Pilot run (measures throughput and memory, ~1-2 h on a T4):
  python scripts/train_sft.py --data data/processed --max-train 2000 --max-steps 120 --out outputs/pilot

T4 notes: no bf16 support -> fp16 autocast with fp32 LoRA weights; gradient checkpointing on.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainerCallback, TrainingArguments)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bilgetr.chat_format import render_text, tokenize_conversation  # noqa: E402

TOOL_TOKEN_IDS = (6, 7)  # <tool_call>, </tool_call>: untrained in the base model (research log 002)


def load_jsonl(path: Path, limit: int | None, seed: int, stratify: bool = True) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    if limit is None or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    if not stratify:
        return rng.sample(rows, limit)
    by_src: dict[str, list] = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    out = []
    for src, rs in by_src.items():  # proportional per-source sample
        k = max(1, round(limit * len(rs) / len(rows)))
        out += rng.sample(rs, min(k, len(rs)))
    rng.shuffle(out)
    return out[:limit]


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, rows, tok, max_len):
        self.items = []
        for r in rows:
            ex = tokenize_conversation(tok, r["messages"], r.get("tools"), max_len=max_len)
            if any(label != -100 for label in ex["labels"]):  # skip if truncation removed all targets
                self.items.append(ex)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(pad_id):
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            labels[i, :L] = torch.tensor(b["labels"])
            mask[i, :L] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
    return fn


def mean_init_tool_tokens(model, ids=TOOL_TOKEN_IDS) -> None:
    """Variant A (docs/CHAT_TEMPLATE.md): set the untrained <tool_call> rows to the mean of the
    ordinary-token rows, in both embed_tokens and lm_head, so the model can learn to emit them."""
    with torch.no_grad():
        for emb in (model.get_input_embeddings(), model.get_output_embeddings()):
            w = emb.weight
            mean = w[256:].float().mean(dim=0)
            for i in ids:
                w[i] = mean.to(w.dtype)


class ThroughputCallback(TrainerCallback):
    def __init__(self, ds_tokens_per_step: float):
        self.t0 = None
        self.tps = ds_tokens_per_step

    def on_step_begin(self, args, state, control, **kw):
        if self.t0 is None:
            self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kw):
        if self.t0 and state.global_step:
            dt = time.time() - self.t0
            logs["tokens_per_sec_est"] = round(state.global_step * self.tps / dt, 1)
            logs["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)


SAMPLE_PROMPTS = [
    ([{"role": "user", "content": "Merhaba! Kendini kısaca tanıtır mısın?"}], None),
    ([{"role": "user", "content": "Ankara'dan İzmir'e arabayla gideceğim, yol için 5 maddelik bir kontrol listesi hazırla."}], None),
    ([{"role": "user", "content": "Bir sınıfta 32 öğrenci var, bunların 3/8'i kız. Kaç erkek öğrenci vardır? Adım adım çöz."}], None),
    ([{"role": "user", "content": "123456789 numaralı kargom nerede?"}],
     [{"type": "function", "function": {"name": "kargo_takip", "description": "Kargo takip numarasıyla gönderinin durumunu sorgular.",
                                        "parameters": {"type": "object", "properties": {"takip_no": {"type": "string", "description": "Kargo takip numarası"}},
                                                       "required": ["takip_no"]}}}]),
]


def generate_samples(model, tok, max_new_tokens=256) -> list[dict]:
    model.eval()
    out = []
    for msgs, tools in SAMPLE_PROMPTS:
        prompt = render_text(msgs, tools, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"), pad_token_id=tok.pad_token_id)
        out.append({"prompt": msgs[-1]["content"], "tools": bool(tools),
                    "output": tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BILGEM-AI/Bilge-9B-base")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-val", type=int, default=200)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--tool-token-init", choices=["mean", "none"], default="mean")
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    data = Path(args.data)
    train_rows = load_jsonl(data / "train.jsonl", args.max_train, args.seed)
    val_rows = load_jsonl(data / "val.jsonl", args.max_val, args.seed)
    train_ds, val_ds = SFTDataset(train_rows, tok, args.max_len), SFTDataset(val_rows, tok, args.max_len)
    avg_tokens = sum(len(x["input_ids"]) for x in train_ds.items) / len(train_ds)
    print(f"train {len(train_ds)} / val {len(val_ds)} examples, avg {avg_tokens:.0f} tokens")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True,
                                               bnb_4bit_compute_dtype=torch.float16),
        dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa")
    if args.tool_token_init == "mean":
        mean_init_tool_tokens(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():  # LoRA weights in fp32 for stable fp16 mixed precision
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_steps=0.03, weight_decay=0.0, max_grad_norm=1.0,
        fp16=True, optim="paged_adamw_8bit", train_sampling_strategy="group_by_length",
        logging_steps=5, eval_strategy="steps", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=2,
        report_to="none", seed=args.seed, dataloader_num_workers=2, remove_unused_columns=False)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collate(tok.pad_token_id),
                      callbacks=[ThroughputCallback(avg_tokens * args.batch * args.grad_accum)])
    t0 = time.time()
    trainer.train(resume_from_checkpoint=args.resume or None)
    train_time = time.time() - t0
    trainer.save_model(f"{args.out}/adapter")
    metrics = trainer.evaluate()
    samples = generate_samples(model, tok)

    summary = {"args": vars(args), "train_examples": len(train_ds), "avg_tokens": avg_tokens,
               "train_hours": round(train_time / 3600, 3), "steps": trainer.state.global_step,
               "max_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "eval": metrics, "log_history": trainer.state.log_history, "samples": samples}
    tokens_seen = trainer.state.global_step * args.batch * args.grad_accum * avg_tokens
    summary["tokens_per_sec"] = round(tokens_seen / train_time, 1)
    summary["hours_per_10M_tokens"] = round(1e7 / summary["tokens_per_sec"] / 3600, 2)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("log_history",)}, ensure_ascii=False, indent=2))
    print("eval ppl:", math.exp(metrics["eval_loss"]))


if __name__ == "__main__":
    main()
