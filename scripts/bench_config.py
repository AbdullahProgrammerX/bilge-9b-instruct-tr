"""Which training setting is fastest on this GPU, and what does the whole v0.2 run cost? (Colab A100/L4, log 028)

Times real training micro-batches (forward, backward, gradient checkpointing on and off) for 4-bit and unquantized base
weights and several batch sizes. Conversation lengths and target shares come from a random sample of the v0.2 data
(scripts/bench_lengths.json); the token ids are random, because speed does not depend on them.

  python scripts/bench_config.py --model BILGEM-AI/Bilge-9B-base --out bench_a100.json
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import train_sft as t

TOTAL_TOKENS = 72_377_527  # docs/data_v02_order.json
UNITS_PER_HOUR = {"A100-SXM4-40GB": 9.59, "A100-SXM4-80GB": 13.1, "RTX PRO 6000": 9.5, "L4": 1.8, "T4": 1.2}  # A100: read in Colab on 2026-12-12 and 13; the others are user reports


def batches(sample: list[list[int]], size: int, k: int) -> list[list[list[int]]]:
    """k batches of similar length, spread evenly over the length distribution (as group_by_length forms them)."""
    s = sorted(sample)
    groups = [s[i:i + size] for i in range(0, len(s) - size + 1, size)]
    return [groups[int((i + 0.5) * len(groups) / k)] for i in range(k)]


def choose(rows: list[dict], limit_gb: float) -> tuple[int, float]:
    """(largest micro-batch to run without checkpointing, tokens per second with that rule)"""
    below = 0
    for r in sorted(rows, key=lambda r: r["padded"]):
        if r.get("sec_off") is None or r["peak_off"] > limit_gb or r["sec_off"] >= r["sec_on"]:
            break
        below = r["padded"]
    sec = sum(r["sec_off"] if r["padded"] <= below else r["sec_on"] for r in rows)
    return below, sum(r["tokens"] for r in rows) / sec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", nargs="*", default=["4bit", "full"])
    ap.add_argument("--batch", type=int, nargs="*", default=[2, 4, 8, 16])
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--lora-r", type=int, default=16, help="measure with the largest rank that will be trained: it needs the most memory")
    a = ap.parse_args()
    sample = json.loads((Path(__file__).parent / "bench_lengths.json").read_text())
    gpu = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    unit = next((u for n, u in UNITS_PER_HOUR.items() if n in gpu), None)
    print(gpu, f"{total:.1f} GB", flush=True)
    results = []

    def step(model, group, size) -> float:
        n = max(x[0] for x in group)
        ids = torch.randint(300, 100_000, (len(group), n), device="cuda")
        mask, labels = torch.zeros_like(ids), torch.full_like(ids, -100)
        for i, (length, targets) in enumerate(group):
            mask[i, :length] = 1
            labels[i, length - targets:length] = ids[i, length - targets:length]
        shift = labels[:, 1:]
        keep = (shift != -100).any(dim=0).nonzero().squeeze(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep, use_cache=False).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), shift[:, keep].reshape(-1), ignore_index=-100)
        loss.backward()
        return loss.item()

    def timed(model, group, size, ckpt) -> tuple[float | None, float]:
        t.set_checkpointing(model, ckpt)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            step(model, group, size)  # warm-up
            torch.cuda.synchronize()
            t0 = time.time()
            step(model, group, size)
            torch.cuda.synchronize()
            return time.time() - t0, torch.cuda.max_memory_allocated() / 1e9
        except torch.OutOfMemoryError:
            for p in model.parameters():
                p.grad = None
            gc.collect()
            torch.cuda.empty_cache()
            return None, 0.0

    for base in a.base:
        model = None
        try:
            torch.manual_seed(0)
            model = t.build_model(argparse.Namespace(model=a.model, tool_token_init="mean", lora_r=a.lora_r, lora_alpha=2 * a.lora_r, precision="bf16", base=base), 0)
            model.train()
            for size in a.batch:
                worst = [[1897, 1850]] * size  # the longest conversation of the pool, nearly all of it trained
                sec, peak = timed(model, worst, size, True)
                if sec is None or peak > 0.92 * total:
                    print(f"{base} batch {size}: the longest batch does not fit ({peak:.1f} GB)", flush=True)
                    break
                rows = []
                for g in batches(sample, size, a.k):
                    on, _ = timed(model, g, size, True)
                    off, peak_off = timed(model, g, size, False)
                    rows.append({"padded": size * max(x[0] for x in g), "tokens": sum(x[0] for x in g), "sec_on": on, "sec_off": off, "peak_off": peak_off})
                below, speed = choose(rows, 0.8 * total)
                hours = TOTAL_TOKENS / speed / 3600
                r = {"base": base, "batch": size, "no_ckpt_below": below, "tokens_per_sec": round(speed), "hours": round(hours, 1),
                     "units": round(hours * unit) if unit else None, "peak_longest_gb": round(peak, 1), "rows": rows}
                results.append(r)
                print({k: v for k, v in r.items() if k != "rows"}, flush=True)
        except torch.OutOfMemoryError:
            print(base, "does not fit on this GPU", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        a.out.write_text(json.dumps({"gpu": gpu, "results": results}, indent=1), encoding="utf-8")
    best = min(results, key=lambda r: r["hours"])
    print("EN HIZLI:", {k: v for k, v in best.items() if k != "rows"})


if __name__ == "__main__":
    main()
