"""Does a training run that is split over sessions equal an uninterrupted one? Tiny random model, CPU, any number of ranks.

Uses the real training code of train_sft.py (data order, optimizer, LR schedule, checkpoint, tool-token rows, time-budget
stop); only the model, fp16 and the 8-bit optimizer are replaced. Each session is a new process, as on Kaggle.

  python scripts/check_resume.py --tokenizer <dir> --work <dir> --nproc 2
  python scripts/check_resume.py --tokenizer <dir> --work <dir> --nproc 1 --gpu paged_adamw_8bit     # the real optimizer, on a GPU
  python scripts/check_resume.py --compare runA runB        # two runs of train_sft.py, e.g. from Kaggle
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def read_trace(run: Path) -> list[dict[int, list[int]]]:
    """Per rank: {step: micro-batch checksums}."""
    files = sorted(run.glob("trace_rank*.jsonl"))
    if not files:
        sys.exit(f"no trace files in {run}")
    return [{r["step"]: r["seen"] for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())} for f in files]


def compare(a: Path, b: Path) -> tuple[bool, float]:
    """(same examples at every step, largest relative weight difference of the final adapters); prints the losses too.

    The first loss logged after a resume is averaged over fewer steps, so that one may differ."""
    from safetensors.torch import load_file
    ta, tb = read_trace(a), read_trace(b)
    same = ta == tb
    seen = [h for rank in tb for hs in rank.values() for h in hs]
    print(f"ranks {len(ta)}/{len(tb)}, steps {len(ta[0])}/{len(tb[0])}, same examples at every step: {same}")
    print(f"micro-batches {len(seen)}, distinct {len(set(seen))}")
    if not same:
        bad = [(r, s) for r, (x, y) in enumerate(zip(ta, tb)) for s in sorted(x.keys() | y.keys()) if x.get(s) != y.get(s)]
        print("first differences (rank, step):", bad[:5])
        print("examples of A never seen in B:", len({h for rank in ta for hs in rank.values() for h in hs} - set(seen)))
    logs = []
    for run in (a, b):
        last = max(run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        hist = json.loads((last / "trainer_state.json").read_text(encoding="utf-8"))["log_history"]
        logs.append({h["step"]: (h["loss"], h["learning_rate"]) for h in hist if "loss" in h})
    for step in sorted(logs[0].keys() & logs[1].keys()):
        print(f"step {step}: loss {logs[0][step][0]:.6f} / {logs[1][step][0]:.6f}  lr {logs[0][step][1]:.3e} / {logs[1][step][1]:.3e}")
    worst = 0.0
    for name in ("adapter_model.safetensors", "tool_tokens.safetensors"):
        wa, wb = load_file(a / "adapter" / name), load_file(b / "adapter" / name)
        assert wa.keys() == wb.keys()
        rel = max(((wa[k].float() - wb[k].float()).norm() / wa[k].float().norm().clamp(min=1e-12)).item() for k in wa if k != "ids")
        print(f"{name}: largest relative difference of a tensor {rel:.2e}")
        worst = max(worst, rel)
    return same, worst


def session(cfg: dict) -> None:
    """One training session in its own process (under torchrun when there are several ranks)."""
    import torch
    import train_sft as t
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    args = argparse.Namespace(**cfg)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    rows = t.load_jsonl(Path(args.data), None, args.seed)
    ds = t.SFTDataset(rows, tok, args.max_len)
    size, r = (1024, 128) if cfg["gpu"] else (32, 4)  # bitsandbytes pages only tensors of 100,000 values or more
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=size, intermediate_size=2 * size, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=1, head_dim=16))
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=["q_proj", "v_proj", "up_proj"]))
    t.tool_tokens.attach(model, init="mean", trainable=True)
    for k in ("tokenizer", "gpu"):
        delattr(args, k)
    targs = t.training_args(args, fp16=False, optim=cfg["gpu"] or "adamw_torch", use_cpu=not cfg["gpu"])
    trainer = t.SFTTrainer(model=model, args=targs, train_dataset=ds, eval_dataset=torch.utils.data.Subset(ds, range(4)),
                           data_collator=t.collate(tok.pad_token_id), callbacks=[])
    t.fit(trainer, model, args, ds, int(os.environ.get("WORLD_SIZE", 1)))
    trainer.save_model(f"{args.out}/adapter")
    if trainer.is_world_process_zero():
        t.tool_tokens.save(model, f"{args.out}/adapter")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, type=Path)
    ap.add_argument("--session")
    ap.add_argument("--tokenizer")
    ap.add_argument("--data", default="data/processed/val.jsonl")
    ap.add_argument("--work", type=Path, default=Path("outputs/check_resume"))
    ap.add_argument("--nproc", type=int, default=2)
    ap.add_argument("--gpu", help="run on the GPU with this optimizer, e.g. paged_adamw_8bit or adamw_torch_fused")
    a = ap.parse_args()
    if a.session:
        return session(json.loads(a.session))
    if a.compare:
        sys.exit(0 if compare(*a.compare)[0] else 1)
    shutil.rmtree(a.work, ignore_errors=True)
    base = dict(tokenizer=a.tokenizer, data=a.data, max_len=512, epochs=1.0, max_steps=24, lr=2e-3, batch=1, grad_accum=4, lora_r=4,
                lora_alpha=8, tool_token_init="mean", save_steps=10, eval_steps=6, time_budget_hours=None, max_val=4, seed=42, gpu=a.gpu)

    def run(out: str, resume: bool = False, stop: int | None = None, **over) -> int:
        cfg = json.dumps(base | dict(out=str(a.work / out), resume=resume, stop_at_step=stop) | over)
        return subprocess.call([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={a.nproc}",
                                __file__, "--session", cfg])

    assert run("full") == 0
    assert run("split", stop=9) == 0               # ends between two regular saves
    assert run("split", resume=True, stop=17) == 0
    assert run("split", resume=True, lr=1e-3) != 0, "changed settings must be refused"
    shutil.copytree(a.work / "split", a.work / "broken")
    assert run("split", resume=True) == 0
    same, diff = compare(a.work / "full", a.work / "split")
    # control: the comparison must notice a resume that lost the optimizer and random state
    last = a.work / "broken/checkpoint-17"
    for f in [last / "optimizer.pt", *last.glob("rng_state*")]:
        f.unlink()
    assert run("broken", resume=True) == 0
    print("--- control: optimizer and random state deleted before the resume")
    _, broken = compare(a.work / "full", a.work / "broken")
    ok = same and diff < 1e-6 and broken > 1e-4
    print("RESUME OK" if ok else "RESUME CHECK FAILED", f"(split {diff:.1e}, control {broken:.1e})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
