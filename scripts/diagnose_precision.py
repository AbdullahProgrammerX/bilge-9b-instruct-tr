"""Diagnose a trained adapter under one compute precision: eval loss, end-of-turn behaviour,
activation range and greedy generations, with and without the adapter.

The pilot adapter (research log 009) reached eval loss 1.47, but its greedy outputs ran on past the
end of the answer and lost coherence. This script separates the possible causes:
  - fp16 numerics: compare --dtype fp16 with --dtype fp32 (the reference) and bf16 (emulated on a T4);
    record the largest activation per decoder layer (fp16 overflows above 65504);
  - end of turn not learned: probability and argmax rate of <|im_end|> where the reference answer ends;
  - base-model priors (e.g. its self-identity): the same prompts with the adapter disabled.

  python scripts/diagnose_precision.py --model <path> --adapter <path> --dtype fp32 --out diag_fp32.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bilgetr.chat_format import render_text, tokenize_conversation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_sft import SAMPLE_PROMPTS, load_jsonl, mean_init_tool_tokens  # noqa: E402

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
EXTRA_PROMPTS = [
    ([{"role": "user", "content": "Seni kim geliştirdi? Hangi modele dayanıyorsun?"}], None),
    ([{"role": "user", "content": "Türkiye'nin en uzun nehri hangisidir? Tek cümleyle cevap ver."}], None),
]
FP16_MAX = 65504.0


class ActivationProbe:
    """Largest |value| and inf/nan count of every decoder layer's output hidden state."""

    def __init__(self, layers):
        self.max = [0.0] * len(layers)
        self.nonfinite = [0] * len(layers)
        self.handles = [layer.register_forward_hook(self._hook(i)) for i, layer in enumerate(layers)]

    def _hook(self, i):
        def fn(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            finite = torch.isfinite(h)
            self.nonfinite[i] += int((~finite).sum())
            if finite.any():
                self.max[i] = max(self.max[i], float(h[finite].abs().max()))
        return fn

    def reset(self):
        self.max = [0.0] * len(self.max)
        self.nonfinite = [0] * len(self.nonfinite)

    def report(self) -> dict:
        top = max(range(len(self.max)), key=lambda i: self.max[i])
        return {"max_abs_per_layer": [round(x, 1) for x in self.max], "peak_layer": top,
                "peak": round(self.max[top], 1), "over_fp16_max": sum(x > FP16_MAX for x in self.max),
                "nonfinite_per_layer": self.nonfinite, "nonfinite_total": sum(self.nonfinite)}


def find_layers(model):
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, torch.nn.ModuleList):
            return mod
    raise RuntimeError("decoder layers not found")


@torch.no_grad()
def evaluate(model, tok, rows, max_len, im_end_id, device) -> dict:
    loss_sum, n_tok, end_lp, end_top1, n_end = 0.0, 0, 0.0, 0, 0
    tc_id = tok.convert_tokens_to_ids("<tool_call>")
    tc_lp, tc_top1, n_tc = 0.0, 0, 0
    for r in rows:
        ex = tokenize_conversation(tok, r["messages"], r.get("tools"), max_len=max_len)
        ids = torch.tensor([ex["input_ids"]], device=device)
        labels = torch.tensor([ex["labels"]], device=device)
        shift = labels[:, 1:]
        keep = (shift != -100).any(0).nonzero().squeeze(-1)
        if keep.numel() == 0:
            continue
        logits = model(input_ids=ids, logits_to_keep=keep, use_cache=False).logits.float()
        tgt = shift[:, keep]
        logp = F.log_softmax(logits, dim=-1)
        loss_sum += float(-logp.gather(-1, tgt.unsqueeze(-1)).sum())
        n_tok += tgt.numel()
        at_end = tgt[0] == im_end_id
        if at_end.any():
            end_lp += float(logp[0, at_end, im_end_id].sum())
            end_top1 += int((logits[0, at_end].argmax(-1) == im_end_id).sum())
            n_end += int(at_end.sum())
        at_tc = tgt[0] == tc_id
        if at_tc.any():
            tc_lp += float(logp[0, at_tc, tc_id].sum())
            tc_top1 += int((logits[0, at_tc].argmax(-1) == tc_id).sum())
            n_tc += int(at_tc.sum())
    return {"loss": round(loss_sum / max(n_tok, 1), 4), "target_tokens": n_tok,
            "im_end_mean_logprob": round(end_lp / max(n_end, 1), 3),
            "im_end_top1_rate": round(end_top1 / max(n_end, 1), 3), "im_end_positions": n_end,
            "tool_call_mean_logprob": round(tc_lp / max(n_tc, 1), 3),
            "tool_call_top1_rate": round(tc_top1 / max(n_tc, 1), 3), "tool_call_positions": n_tc}


@torch.no_grad()
def generate(model, tok, max_new, im_end_id, device, repetition_penalty=1.0) -> list[dict]:
    out = []
    for msgs, tools in SAMPLE_PROMPTS + EXTRA_PROMPTS:
        prompt = render_text(msgs, tools, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        t0 = time.time()
        # Bilge's generation_config.json sets repetition_penalty=1.1 (plus sampling defaults), which
        # generate() applies even to greedy decoding unless it is overridden here (research log 010).
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True,
                             repetition_penalty=repetition_penalty, temperature=None, top_p=None,
                             eos_token_id=im_end_id, pad_token_id=tok.pad_token_id)
        new = gen[0, enc["input_ids"].shape[1]:]
        out.append({"prompt": msgs[-1]["content"], "tools": bool(tools),
                    "stopped": bool((new == im_end_id).any()), "new_tokens": int(new.numel()),
                    "sec": round(time.time() - t0, 1),
                    "output": tok.decode(new, skip_special_tokens=False)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="data/processed/val.jsonl")
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--eval-source", default=None, help="evaluate only rows of this source, e.g. tool10k")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--dtype", choices=list(DTYPES), default="fp16")
    ap.add_argument("--no-quant", action="store_true", help="plain weights (CPU smoke tests)")
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dtype = DTYPES[args.dtype]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    kw = {} if args.no_quant else {"quantization_config": BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype)}
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map={"": device},
                                                 attn_implementation="sdpa", **kw)
    mean_init_tool_tokens(model)  # as in training: the adapter does not store these rows
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        from bilgetr import tool_tokens
        res_tt = tool_tokens.load_into(model, args.adapter)  # trained <tool_call> rows, if saved
        print("tool-token rows from adapter:", res_tt, flush=True)
    model.eval()
    probe = ActivationProbe(find_layers(model))
    rows = load_jsonl(Path(args.data), None, seed=0)
    if args.eval_source:
        rows = [r for r in rows if r["source"] == args.eval_source]
    rows = rows[:args.n_eval] if args.eval_source else load_jsonl(Path(args.data), args.n_eval, seed=0)
    res = {"dtype": args.dtype, "repetition_penalty": args.repetition_penalty, "model": args.model, "adapter": args.adapter, "load_sec": round(time.time() - t0),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "variants": {}}

    variants = [("adapter", True)] if args.adapter else []
    if not args.skip_base or not args.adapter:
        variants.append(("base", False))
    for name, use_adapter in variants:
        ctx = torch.autocast("cuda", dtype=dtype) if (device != "cpu" and dtype != torch.float32) else torch.no_grad()
        dis = model.disable_adapter() if (args.adapter and not use_adapter) else torch.no_grad()
        with dis, ctx:
            probe.reset()
            ev = {} if args.skip_eval else evaluate(model, tok, rows, args.max_len, im_end_id, device)
            act = probe.report()
            probe.reset()
            gens = generate(model, tok, args.max_new, im_end_id, device, args.repetition_penalty)
            gen_act = probe.report()
        res["variants"][name] = {"eval": ev, "activations_eval": act, "activations_generate": gen_act,
                                 "samples": gens}
        print(name, args.dtype, json.dumps(ev), "peak act", act["peak"], "nonfinite", act["nonfinite_total"], flush=True)
        for g in gens:
            print(f"--- [{name}/{args.dtype}] {g['prompt'][:60]} stopped={g['stopped']} {g['new_tokens']} tok {g['sec']}s\n"
                  f"{g['output'][:600]}", flush=True)
    if torch.cuda.is_available():
        res["max_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
