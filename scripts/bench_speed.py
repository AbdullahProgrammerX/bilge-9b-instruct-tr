"""Time and memory of one training micro-batch with and without gradient checkpointing, per sequence length (one GPU).

Also checks that the two give the same loss and gradients (dropout off), since a speed-up must not change the training.
  python scripts/bench_speed.py --model $MODEL --out /kaggle/working/bench.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import train_sft as t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", type=int, nargs="*", default=[256, 512, 768, 1024, 1280, 1536, 2048])
    ap.add_argument("--repeat", type=int, default=4)
    a = ap.parse_args()
    args = argparse.Namespace(model=a.model, tool_token_init="mean", lora_r=16, lora_alpha=32)
    torch.manual_seed(0)
    model = t.build_model(args, 0)
    model.train()
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    text = torch.randint(300, 100_000, (1, max(a.lengths)), device="cuda")

    def micro_batch(n: int) -> float:
        ids = text[:, :n]
        # as in SFTTrainer.compute_loss: logits only where there is a target (about 2/3 of the tokens)
        keep = torch.arange(n // 3, n - 1, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=keep, use_cache=False).logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), ids[:, keep + 1].view(-1))
        (loss * 1024).backward()  # a fixed loss scale, as the gradient scaler would apply
        return loss.item()

    def zero() -> None:
        for p in params.values():
            p.grad = None

    rows = []
    for on in (True, False):
        t.set_checkpointing(model, on)
        for n in a.lengths:
            row = {"length": n, "checkpointing": on}
            try:
                zero()
                micro_batch(n)  # warm-up
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(a.repeat):
                    micro_batch(n)
                torch.cuda.synchronize()
                row |= {"sec": round((time.time() - t0) / a.repeat, 3), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            except torch.OutOfMemoryError:
                row["oom"] = True
                zero()
                torch.cuda.empty_cache()
            rows.append(row)
            print(row, flush=True)

    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    got = []
    for on in (True, True, False):  # twice with checkpointing: how far apart are two equal runs?
        t.set_checkpointing(model, on)
        zero()
        loss = micro_batch(512)
        got.append((loss, {n: p.grad.float().cpu().clone() for n, p in params.items()}))
    rel = lambda x, y: max(((x[k] - y[k]).norm() / x[k].norm().clamp(min=1e-12)).item() for k in x)
    same = {"losses": [g[0] for g in got], "grad_diff_repeat": rel(got[0][1], got[1][1]), "grad_diff_no_ckpt": rel(got[0][1], got[2][1])}
    print(same)
    Path(a.out).write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "rows": rows, "equality": same}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
