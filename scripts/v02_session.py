"""One Kaggle session of the v0.2 training run. The first session also measures the speed and fixes the size of the run.

First session: check the data, run scripts/bench_speed.py, choose the longest sequence that safely fits without gradient
checkpointing, and from the resulting speed the number of steps that fits into the planned GPU hours. The decision goes to
<out>/plan.json, and every later session follows it. If training crashes (for example out of memory), it continues once
from the last checkpoint with checkpointing always on, the setting v0.1 used.

  python scripts/v02_session.py --model $MODEL --data <dir> --out /kaggle/working/v02 --hours 11.6 [--resume]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PER_STEP = 32  # 2 GPUs x 16 accumulation steps x 1 conversation
V01_TOKENS_PER_SEC = 323  # measured in v0.1 with checkpointing always on (log 016)
SAFE_GB = 12.0  # of 15.6 GB: real batches have other token shares and fragment the memory more than the benchmark
MARGIN_H = 0.6  # reserved per session for loading the data and model, the last evaluation and saving


def sec(rows: dict[int, float], n: int) -> float:
    """Seconds for a sequence of n tokens, linear between the measured lengths."""
    xs = sorted(rows)
    if n <= xs[0]:
        return rows[xs[0]] * max(n / xs[0], 0.3)
    for lo, hi in zip(xs, xs[1:]):
        if n <= hi:
            return rows[lo] + (rows[hi] - rows[lo]) * (n - lo) / (hi - lo)
    return rows[xs[-1]] * n / xs[-1]


def make_plan(bench: dict, lengths: list[int], hours: float) -> dict:
    on = {r["length"]: r["sec"] for r in bench["rows"] if r["checkpointing"] and "sec" in r}
    off = {r["length"]: r for r in bench["rows"] if not r["checkpointing"]}
    eq = bench["equality"]
    same = eq["grad_diff_no_ckpt"] <= max(2 * eq["grad_diff_repeat"], 1e-3)  # otherwise the speed-up would change the training
    limit = 0
    for n in sorted(off):
        r = off[n]
        if not same or "sec" not in r or r["peak_gb"] > SAFE_GB or r["sec"] >= on.get(n, 0):
            break
        limit = n
    fast = {n: r["sec"] for n, r in off.items() if n <= limit}
    old = sum(sec(on, n) for n in lengths)
    new = sum(sec(fast, n) if n <= limit else sec(on, n) for n in lengths)
    full_hours = sum(lengths) / V01_TOKENS_PER_SEC / 3600 * new / old
    steps = min(len(lengths) // PER_STEP, int(hours / full_hours * len(lengths) / PER_STEP))
    return {"no_ckpt_below": limit, "same_gradients": same, "speedup": round(old / new, 3), "full_pool_hours": round(full_hours, 1),
            "planned_hours": hours, "steps": steps, "first": steps * PER_STEP, "share_of_pool": round(steps * PER_STEP / len(lengths), 3)}


def run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT, env={**os.environ, "USE_HUB_KERNELS": "0"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hours", type=float, required=True, help="length of this session, counted from SESSION_T0")
    ap.add_argument("--plan-hours", type=float, default=46.0, help="training hours available for the whole run (first session)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    t0 = float(os.environ.get("SESSION_T0", time.time()))
    for f, want in json.loads((ROOT / "scripts/v02_sha256.json").read_text()).items():
        if hashlib.sha256((a.data / f).read_bytes()).hexdigest() != want:
            sys.exit(f"{f} is not the approved v0.2 file")
    a.out.mkdir(parents=True, exist_ok=True)
    plan_file = a.out / "plan.json"
    if a.resume:
        plan = json.loads(plan_file.read_text())
    else:
        bench = a.out / "bench.json"
        if run([sys.executable, "scripts/bench_speed.py", "--model", a.model, "--out", str(bench)]):
            sys.exit("the speed benchmark failed")
        plan = make_plan(json.loads(bench.read_text()), json.loads((a.data / "lengths.json").read_text()), a.plan_hours)
        plan_file.write_text(json.dumps(plan, indent=1))
    print("plan:", json.dumps(plan), flush=True)

    def train(no_ckpt_below: int, resume: bool) -> int:
        left = a.hours - (time.time() - t0) / 3600 - MARGIN_H
        if left < 0.2:
            sys.exit("no time left in this session")
        return run([sys.executable, "scripts/train_sft.py", "--model", a.model, "--data", str(a.data), "--out", str(a.out),
                    "--first", str(plan["first"]), "--max-steps", str(plan["steps"]), "--save-steps", "50", "--eval-steps", "250",
                    "--no-ckpt-below", str(no_ckpt_below), "--time-budget-hours", f"{left:.2f}"] + (["--resume"] if resume else []))

    if train(plan["no_ckpt_below"], a.resume):
        if not plan["no_ckpt_below"]:
            sys.exit("training failed")
        print("training stopped with an error; continuing with gradient checkpointing always on", flush=True)
        has_ckpt = any(a.out.glob("checkpoint-*"))
        if not has_ckpt:
            for f in a.out.glob("trace_rank*.jsonl"):  # the run starts again from step 0
                f.unlink()
        plan["no_ckpt_below"] = 0
        plan_file.write_text(json.dumps(plan, indent=1))
        if train(0, has_ckpt):
            sys.exit("training failed")
    done = json.loads((a.out / "summary.json").read_text(encoding="utf-8"))["steps"]
    print(f"step {done} of {plan['steps']}: " + ("the run is finished" if done >= plan["steps"] else "start the next session"), flush=True)


if __name__ == "__main__":
    main()
