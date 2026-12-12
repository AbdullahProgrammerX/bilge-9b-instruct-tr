"""Merge a Sezgi adapter (LoRA + tool-token rows) into Bilge-9B-base and save a plain bf16 model.

Checks before saving that the merged model gives the same next-token predictions as base + adapter.
The saved folder has our chat template and repetition_penalty 1.0. The tokenizer stays unchanged: the GGUF converter
recognizes it by a hash that includes the automatic BOS, so the BOS is switched off in the GGUF file instead.

  python scripts/export_merged.py --model $MODEL --adapter outputs/v01/v01/adapter --out /tmp/sezgi
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bilgetr import tool_tokens  # noqa: E402
from bilgetr.chat_format import DEFAULT_TOOL_SYSTEM, render_text  # noqa: E402

TOOL = {"type": "function", "function": {"name": "hava_durumu", "description": "Bir şehrin hava durumunu verir.",
        "parameters": {"type": "object", "properties": {"sehir": {"type": "string"}}, "required": ["sehir"]}}}
CALL = {"name": "hava_durumu", "arguments": {"sehir": "Ankara"}}


def probe(model, tok):
    """Logits at every position of one chat and one tool conversation."""
    import torch
    texts = [render_text([{"role": "system", "content": DEFAULT_TOOL_SYSTEM},
                          {"role": "user", "content": "Türkiye'nin başkenti neresi?"},
                          {"role": "assistant", "content": "Türkiye'nin başkenti Ankara'dır."}]),
             render_text([{"role": "user", "content": "Ankara'da hava nasıl?"},
                          {"role": "assistant", "content": "", "tool_calls": [CALL]}], [TOOL])]
    with torch.inference_mode():
        return [model(**tok(t, add_special_tokens=False, return_token_type_ids=False, return_tensors="pt")).logits[0].float() for t in texts]


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    if not tool_tokens.load_into(model, a.adapter):
        sys.exit("the adapter has no tool-token rows")
    before = probe(model, tok)
    tool_tokens.merge_into(model)
    model = model.merge_and_unload(safe_merge=True)
    after = probe(model, tok)
    same = [float((x.argmax(-1) == y.argmax(-1)).float().mean()) for x, y in zip(before, after)]
    kl = [float(torch.nn.functional.kl_div(y.log_softmax(-1), x.log_softmax(-1), log_target=True, reduction="batchmean"))
          for x, y in zip(before, after)]
    print(f"merged vs adapter: same top token at {same} of positions, mean KL {kl}", flush=True)
    if min(same) < 0.95 or max(kl) > 0.01:
        sys.exit("MERGE CHECK FAILED")
    print("MERGE OK", flush=True)

    model.generation_config.repetition_penalty = 1.0  # Bilge ships 1.1, which prevents stopping (log 011)
    model.save_pretrained(a.out, max_shard_size="5GB")
    tok.chat_template = (ROOT / "bilgetr/chat_template.jinja").read_text(encoding="utf-8")
    tok.save_pretrained(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
