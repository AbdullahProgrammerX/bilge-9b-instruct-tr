"""QLoRA SFT of Bilge-9B-base on a single 16 GB GPU (Kaggle T4).

Plain transformers + PEFT + bitsandbytes (no Unsloth), so it works with transformers>=5,
which Bilge requires. The chat format comes from bilgetr/chat_format.py.

Pilot run (measures throughput and memory, ~1-2 h on a T4):
  python scripts/train_sft.py --data data/processed --max-train 2000 --max-steps 120 --out outputs/pilot
Several GPUs (Kaggle "T4 x2"): started with plain `python`, the script downloads the model once
and relaunches itself under torchrun with one process per GPU. Each process holds its own 4-bit
copy of the model, and DDP syncs the LoRA gradients. Without this, Trainer puts n_gpu examples in
every micro-batch on GPU 0, which ran out of memory in the first pilot (research log 008).

T4: no bf16 support -> --precision fp16 (default) with fp32 LoRA weights; gradient checkpointing on.
A100/L4 (Colab): --precision bf16, larger --batch with the same --batch x --grad-accum = 32, optionally --base full.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainerCallback, TrainingArguments)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bilgetr import tool_tokens  # noqa: E402
from bilgetr.chat_format import render_text, tokenize_conversation  # noqa: E402

TOOL_TOKEN_IDS = (6, 7)  # <tool_call>, </tool_call>: untrained in the base model (research log 002)


def load_jsonl(path: Path, limit: int | None, seed: int, stratify: bool = True,
               keep_sources: tuple[str, ...] = ()) -> list[dict]:
    """All rows, or a per-source proportional sample of `limit` rows. Rows of `keep_sources` (e.g. the
    small identity set) are always kept in full and come on top of the sample."""
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    if limit is None or limit >= len(rows):
        return rows
    kept = [r for r in rows if r["source"] in keep_sources]
    if kept:
        rest = load_jsonl_rows([r for r in rows if r["source"] not in keep_sources], limit, seed, stratify)
        out = kept + rest
        random.Random(seed).shuffle(out)
        return out
    return load_jsonl_rows(rows, limit, seed, stratify)


def load_jsonl_rows(rows: list[dict], limit: int, seed: int, stratify: bool) -> list[dict]:
    if limit >= len(rows):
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
                # compact arrays: as Python ints the v0.2 pool would take several GB in every process
                self.items.append({k: np.asarray(ex[k], dtype=np.int32) for k in ("input_ids", "labels")})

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
            ids[i, :L] = torch.as_tensor(b["input_ids"])
            labels[i, :L] = torch.as_tensor(b["labels"])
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


class SFTTrainer(Trainer):
    """Computes lm_head logits only at positions with a trained target.

    Bilge's vocabulary has 144k entries, so full fp32 logits for a 2k-token sequence take about
    1.2 GB, and their gradient as much again. Most positions are prompt tokens with label -100. The
    positions are passed as a `logits_to_keep` index tensor, so the call still goes through the
    DDP wrapper. Loss normalization follows Trainer.compute_loss: a sum divided by the global number
    of target tokens in the accumulated batch, rescaled by the number of processes."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.no_ckpt_below = 0  # micro-batches of up to this many tokens (with padding) run without gradient checkpointing
        self.seen: list[int] = []  # checksums of this step's micro-batches, see BatchTraceCallback

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        if self.no_ckpt_below and model.training:
            set_checkpointing(model, inputs["input_ids"].numel() > self.no_ckpt_below)
        if model.training:
            self.seen.append(zlib.crc32(inputs["input_ids"].cpu().numpy().tobytes()))
        shift = labels[:, 1:]
        keep = (shift != -100).any(dim=0).nonzero().squeeze(-1)
        if keep.numel() == 0:  # cannot happen after SFTDataset filtering; keep the graph valid anyway
            keep = torch.zeros(1, dtype=torch.long, device=labels.device)
        outputs = model(**inputs, logits_to_keep=keep, use_cache=False)
        logits = outputs.logits
        target = shift[:, keep]
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), target.reshape(-1),
                               ignore_index=-100, reduction="sum")
        if num_items_in_batch is None:
            loss = loss / (target != -100).sum().clamp(min=1)
        else:
            loss = loss / num_items_in_batch
            if self.args.average_tokens_across_devices:
                loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss


class ToolTokenSaveCallback(TrainerCallback):
    """Trainer checkpoints hold only the LoRA adapter; store the trainable tool-token rows beside it."""

    def __init__(self, model):
        self.model = model

    def on_save(self, args, state, control, **kw):
        if state.is_world_process_zero:
            tool_tokens.save(self.model, Path(args.output_dir) / f"checkpoint-{state.global_step}")


def restore_paged_state(optimizer, get_paged) -> int:
    """Copy a loaded optimizer state back into paged (CUDA managed) memory, value for value. Returns the tensor count.

    bitsandbytes marks its paged tensors with `is_paged`. The mark survives saving and loading, the memory does not: the
    loaded tensor is ordinary CPU memory, and the first step aborts the process in cprefetch (log 022)."""
    n = 0
    for p, state in optimizer.state.items():
        for k, v in state.items():
            if torch.is_tensor(v) and getattr(v, "is_paged", False):
                buf = get_paged(*v.shape, dtype=v.dtype, device=p.device)
                buf.copy_(v)
                optimizer.page_mng.paged_tensors.append(buf)
                state[k] = buf
                n += 1
    return n


class PagedStateCallback(TrainerCallback):
    """Runs restore_paged_state after Trainer has loaded the checkpoint and before the first step."""

    def on_train_begin(self, args, state, control, optimizer=None, **kw):
        opt = getattr(optimizer, "optimizer", optimizer)  # inside accelerate's wrapper
        if getattr(opt, "is_paged", False):
            from bitsandbytes import functional as bnb
            n = restore_paged_state(opt, bnb.get_paged)
            if state.is_world_process_zero:
                print(f"optimizer state restored; {n} of its tensors had to be copied back to paged memory", flush=True)


class BatchTraceCallback(TrainerCallback):
    """Writes which examples every optimizer step used, one file per rank, so that a run split over several sessions can
    be checked: no example skipped and none seen twice. Steps repeated after a resume are appended; the last line wins."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kw):
        with open(Path(args.output_dir) / f"trace_rank{args.process_index}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": state.global_step, "seen": self.trainer.seen}) + "\n")
        self.trainer.seen.clear()


def check_same_run(out: Path, config: dict, resuming: bool) -> None:
    """A resumed session must continue the same run: same data, settings and library versions."""
    f = out / "run_config.json"
    if resuming:
        old = json.loads(f.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), config.get(k)) for k in sorted(old.keys() | config.keys()) if old.get(k) != config.get(k)}
        if diff:
            sys.exit(f"refusing to resume, the run has changed (old, new): {diff}")
    else:
        f.write_text(json.dumps(config, indent=1), encoding="utf-8")


def data_fingerprint(ds: SFTDataset) -> str:
    """Hash of the exact token ids and labels, in order."""
    h = hashlib.sha256()
    for ex in ds.items:
        h.update(json.dumps([ex["input_ids"].tolist(), ex["labels"].tolist()]).encode())
    return h.hexdigest()[:16]


class ThroughputCallback(TrainerCallback):
    """Logs real throughput from Trainer's own count of non-padding input tokens (all processes)."""

    def __init__(self):
        self.t0 = None
        self.tokens0 = 0

    def on_step_begin(self, args, state, control, **kw):
        if self.t0 is None:
            self.t0 = time.time()
            self.tokens0 = state.num_input_tokens_seen

    def on_log(self, args, state, control, logs=None, **kw):
        if self.t0 and state.global_step:
            dt = time.time() - self.t0
            logs["tokens_per_sec"] = round((state.num_input_tokens_seen - self.tokens0) / dt, 1)
            logs["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)


class HealthCallback(TrainerCallback):
    """Ends a broken run with an error before it can save: a gradient that is not finite, or a validation loss clearly above
    the best one so far. Trainer alone goes on, and its log hides NaN losses (log 032)."""

    def __init__(self, margin: float = 0.1):
        self.margin = margin

    def on_log(self, args, state, control, logs=None, **kw):
        for k in ("loss", "eval_loss") + (() if args.fp16 else ("grad_norm",)):  # the fp16 loss scaler skips such steps itself
            if k in (logs or {}) and not math.isfinite(float(logs[k])):
                raise RuntimeError(f"step {state.global_step}: {k} is {logs[k]}, stopping before anything is saved")
        if "eval_loss" in (logs or {}):
            best = min([h["eval_loss"] for h in state.log_history if "eval_loss" in h], default=math.inf)
            if float(logs["eval_loss"]) > best + self.margin:
                raise RuntimeError(f"step {state.global_step}: validation loss {logs['eval_loss']} against {best} before, stopping")


class TimeBudgetCallback(TrainerCallback):
    """Stops training cleanly (and saves) once a wall-clock budget is spent, so a Kaggle session
    (12 h hard limit) never kills the job before the adapter is written. The decision is
    all-reduced so every DDP rank stops on the same step (one rank stopping alone would hang)."""

    def __init__(self, hours: float | None, stop_at_step: int | None = None):
        self.budget = hours * 3600 if hours else math.inf
        self.stop_at_step = stop_at_step or math.inf
        self.t0 = time.time()
        self.triggered_at_step = None

    def on_step_end(self, args, state, control, **kw):
        flag = torch.tensor([float(time.time() - self.t0 > self.budget or state.global_step >= self.stop_at_step)],
                            device="cuda" if torch.cuda.is_available() else "cpu")
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        if flag.item() > 0:
            self.triggered_at_step = state.global_step
            control.should_training_stop = True
            control.should_save = True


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
        with torch.no_grad(), torch.autocast("cuda", dtype=next(p.dtype for n, p in model.named_parameters() if n.endswith("norm.weight"))):
            # override Bilge's generation_config defaults (repetition_penalty=1.1, sampling): log 010
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 repetition_penalty=1.0, temperature=None, top_p=None,
                                 eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"), pad_token_id=tok.pad_token_id)
        out.append({"prompt": msgs[-1]["content"], "tools": bool(tools),
                    "output": tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)})
    return out


def relaunch_ddp(model_id: str) -> None:
    """Re-run this script under torchrun, one process per visible GPU, and exit with its status.
    The model is downloaded first so the ranks do not race on the Hugging Face cache."""
    if not Path(model_id).exists():  # a Hub id, not a local copy
        from huggingface_hub import snapshot_download
        snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
    n = torch.cuda.device_count()
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}",
           str(Path(__file__).resolve()), *sys.argv[1:]]
    print(f"{n} GPUs: relaunching under torchrun", flush=True)
    sys.exit(subprocess.call(cmd))


def build_model(args, local_rank: int):
    """Frozen base model (4-bit, or unquantized with --base full) with fp32 LoRA weights and trainable tool-token rows."""
    dtype = torch.bfloat16 if getattr(args, "precision", "fp16") == "bf16" else torch.float16
    quant = None if getattr(args, "base", "4bit") == "full" else BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, dtype=dtype, device_map={"": local_rank}, attn_implementation="sdpa")
    if args.tool_token_init == "frozen-mean":  # pilot behaviour (log 009): rows never learn
        mean_init_tool_tokens(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    if args.tool_token_init == "mean":  # trainable <tool_call> rows (log 011)
        tool_tokens.attach(model, init="mean", trainable=True)
    for p in model.parameters():  # LoRA weights in fp32 for stable fp16 mixed precision
        if p.requires_grad:
            p.data = p.data.float()
    return model


def set_checkpointing(model, on: bool) -> None:
    """Switch gradient checkpointing per layer. It only trades memory for recomputation: the gradients stay the same."""
    for m in model.modules():
        if "gradient_checkpointing" in m.__dict__:
            m.gradient_checkpointing = on


def training_args(args, **over) -> TrainingArguments:
    """The one definition of the training settings (scripts/check_resume.py overrides only the GPU-specific ones)."""
    return TrainingArguments(**{**dict(
        output_dir=args.out, num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_steps=0.03, weight_decay=0.0, max_grad_norm=1.0,
        fp16=getattr(args, "precision", "fp16") == "fp16", bf16=getattr(args, "precision", "fp16") == "bf16", optim=getattr(args, "optim", "paged_adamw_8bit"), train_sampling_strategy="group_by_length",
        logging_steps=5, eval_strategy="steps", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=2,
        report_to="none", seed=args.seed, dataloader_num_workers=2, remove_unused_columns=False,
        include_num_input_tokens_seen="non_padding", ddp_find_unused_parameters=False), **over})


def fit(trainer: SFTTrainer, model, args, train_ds: SFTDataset, world: int) -> tuple[float, TimeBudgetCallback | None]:
    """Train from the start or from the last checkpoint. Returns (training seconds of this session, budget callback)."""
    import peft
    import transformers
    from transformers.trainer_utils import get_last_checkpoint
    out = Path(args.out)
    last = get_last_checkpoint(args.out) if out.exists() else None
    if args.resume and not last:
        sys.exit(f"--resume: no checkpoint in {args.out}")
    if not args.resume and last:
        sys.exit(f"{args.out} already holds {last}: use --resume or another --out")
    if trainer.is_world_process_zero():
        out.mkdir(parents=True, exist_ok=True)
        per_run = ("model", "data", "out", "resume", "time_budget_hours", "stop_at_step", "max_val", "save_steps", "eval_steps",
                   "no_ckpt_below")
        config = {k: v for k, v in vars(args).items() if k not in per_run}
        config |= {"data_sha256": data_fingerprint(train_ds), "train_examples": len(train_ds), "world_size": world,
                   "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
        check_same_run(out, config, args.resume)
    trainer.add_callback(BatchTraceCallback(trainer))
    trainer.add_callback(HealthCallback())
    if args.tool_token_init == "mean":
        trainer.add_callback(ToolTokenSaveCallback(model))
    budget = None
    if args.time_budget_hours or args.stop_at_step:
        budget = TimeBudgetCallback(args.time_budget_hours, args.stop_at_step)
        trainer.add_callback(budget)
    if args.resume:
        trainer.add_callback(PagedStateCallback())
    if args.resume and args.tool_token_init == "mean":
        if not tool_tokens.load_into(model, last, trainable=True):
            sys.exit(f"{last} has no {tool_tokens.FILENAME}")
        if trainer.is_world_process_zero():
            print("tool-token rows restored from", last)
    t0 = time.time()
    if budget:
        budget.t0 = t0
    trainer.train(resume_from_checkpoint=last if args.resume else None)
    return time.time() - t0, budget


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BILGEM-AI/Bilge-9B-base")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--first", type=int, default=None, help="use only the first N rows of train.jsonl (ordered by scripts/order_v02.py)")
    ap.add_argument("--max-val", type=int, default=200)
    ap.add_argument("--keep-sources", nargs="*", default=["identity"],
                    help="sources always used in full, on top of --max-train sampling")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--tool-token-init", choices=["mean", "frozen-mean", "none"], default="mean",
                    help="mean: trainable rows initialized to the mean (default); frozen-mean: pilot behaviour")
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--time-budget-hours", type=float, default=None,
                    help="stop training (and save) after this many hours of training wall time")
    ap.add_argument("--no-ckpt-below", type=int, default=0, help="no gradient checkpointing for micro-batches of up to this many tokens, padding included (log 020)")
    ap.add_argument("--precision", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--base", choices=["4bit", "full"], default="4bit", help="full: unquantized base weights, needs about 18 GB more than the activations")
    ap.add_argument("--optim", default="paged_adamw_8bit", help="adamw_torch_fused: full-precision optimizer state, if the GPU has room")
    ap.add_argument("--stop-at-step", type=int, default=None, help="end this session (and save) at this step; the LR schedule still covers the whole run")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if "LOCAL_RANK" not in os.environ and torch.cuda.device_count() > 1:
        relaunch_ddp(args.model)
    torch.manual_seed(args.seed)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if torch.cuda.device_count() > world:
        sys.exit(f"{torch.cuda.device_count()} GPUs but {world} process(es): "
                 "launch with torchrun --nproc_per_node <n_gpus> (see the module docstring)")
    torch.cuda.set_device(local_rank)
    is_main = local_rank == 0

    tok = AutoTokenizer.from_pretrained(args.model)
    data = Path(args.data)
    train_rows = load_jsonl(data / "train.jsonl", args.max_train, args.seed, keep_sources=tuple(args.keep_sources))
    if args.first:
        train_rows = train_rows[:args.first]
    val_rows = load_jsonl(data / "val.jsonl", args.max_val, args.seed)
    train_ds, val_ds = SFTDataset(train_rows, tok, args.max_len), SFTDataset(val_rows, tok, args.max_len)
    avg_tokens = sum(len(x["input_ids"]) for x in train_ds.items) / len(train_ds)
    if is_main:
        print(f"train {len(train_ds)} / val {len(val_ds)} examples, avg {avg_tokens:.0f} tokens, {world} GPU(s)")

    model = build_model(args, local_rank)
    if is_main:
        model.print_trainable_parameters()

    throughput = ThroughputCallback()
    trainer = SFTTrainer(model=model, args=training_args(args), train_dataset=train_ds, eval_dataset=val_ds,
                         data_collator=collate(tok.pad_token_id), callbacks=[throughput])
    trainer.no_ckpt_below = args.no_ckpt_below
    train_time, budget = fit(trainer, model, args, train_ds, world)
    trainer.save_model(f"{args.out}/adapter")
    if args.tool_token_init == "mean" and is_main:
        tool_tokens.save(model, f"{args.out}/adapter")
    metrics = trainer.evaluate()
    mem = torch.tensor([torch.cuda.max_memory_allocated() / 1e9], device=f"cuda:{local_rank}")
    if world > 1:
        torch.distributed.all_reduce(mem, op=torch.distributed.ReduceOp.MAX)
    if not is_main:
        return
    samples = generate_samples(model, tok)

    tokens_seen = int(trainer.state.num_input_tokens_seen)
    session_tokens = tokens_seen - int(throughput.tokens0)  # a resumed run starts with the earlier sessions' count
    summary = {"args": vars(args), "world_size": world, "train_examples": len(train_ds), "avg_tokens": avg_tokens,
               "train_hours": round(train_time / 3600, 3), "steps": trainer.state.global_step, "planned_steps": trainer.state.max_steps,
               "tokens_seen": tokens_seen, "session_tokens": session_tokens,
               "stopped_by_time_budget_at_step": budget.triggered_at_step if budget else None,
               "max_gpu_mem_gb": round(mem.item(), 2),
               "eval": metrics, "log_history": trainer.state.log_history, "samples": samples}
    summary["tokens_per_sec"] = round(session_tokens / train_time, 1)
    summary["hours_per_10M_tokens"] = round(1e7 / summary["tokens_per_sec"] / 3600, 2)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("log_history",)}, ensure_ascii=False, indent=2))
    print("eval ppl:", math.exp(metrics["eval_loss"]))


if __name__ == "__main__":
    main()
