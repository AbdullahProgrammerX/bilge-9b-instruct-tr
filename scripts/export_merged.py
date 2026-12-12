"""Merge a Sezgi adapter (LoRA + tool-token rows) into Bilge-9B-base and save a plain 16-bit model.

Checks before saving that the merged model gives the same next-token predictions as base + adapter. Both sides are
computed in float32: in bf16 the arithmetic alone changes the predictions, and that would hide or imitate a merge error.
The saved folder has our chat template and repetition_penalty 1.0. The tokenizer stays unchanged: the GGUF converter
recognizes it by a hash that includes the automatic BOS, so the BOS is switched off in the GGUF file instead.

  python scripts/export_merged.py --model $MODEL --adapter outputs/v01/v01/adapter --out /tmp/sezgi
"""
from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bilgetr import tool_tokens  # noqa: E402
from bilgetr.chat_format import DEFAULT_TOOL_SYSTEM, render_text  # noqa: E402

TOOL = {"type": "function", "function": {"name": "hava_durumu", "description": "Bir şehrin hava durumunu verir.",
        "parameters": {"type": "object", "properties": {"sehir": {"type": "string"}}, "required": ["sehir"]}}}
CALL = {"name": "hava_durumu", "arguments": {"sehir": "Ankara"}}


def sample_texts() -> list[str]:
    chat = [("Türkiye'nin başkenti neresi?", "Türkiye'nin başkenti Ankara'dır."),
            ("Sen kimsin?", "Ben Sezgi, Abdullah Doğan tarafından geliştirilen bir Türkçe yapay zekâ asistanıyım."),
            ("Bir sınıfta 24 öğrenci var, üçte biri kız. Kaç erkek öğrenci var?",
             "24 öğrencinin üçte biri 24 / 3 = 8 kız öğrencidir. Erkek öğrenci sayısı 24 - 8 = 16 olur. Cevap: 16"),
            ("Fotosentez nedir, kısaca anlat.",
             "Fotosentez, bitkilerin güneş ışığını kullanarak su ve karbondioksitten besin üretmesidir. Bu sırada oksijen açığa çıkar."),
            ("Python'da bir listeyi nasıl ters çeviririm?",
             "`liste[::-1]` yeni bir ters liste döndürür, `liste.reverse()` ise listeyi yerinde ters çevirir.")]
    texts = [render_text([{"role": "system", "content": DEFAULT_TOOL_SYSTEM}, {"role": "user", "content": q},
                          {"role": "assistant", "content": r}]) for q, r in chat]
    return texts + [render_text([{"role": "user", "content": "Ankara'da hava nasıl?"},
                                 {"role": "assistant", "content": "", "tool_calls": [CALL]}], [TOOL])]


@contextmanager
def exact(model, lora_into=None):
    """Compute in float32 although the weights are stored in 16 bits: each block is widened just before it runs and
    put back afterwards, so a 9B model fits in 30 GB of RAM. The stored weights do not change.

    lora_into: also add the LoRA update to each weight and round the sum to this dtype, as a merge would."""
    import torch
    from peft.tuners.lora import LoraLayer
    core = tool_tokens._core(model)
    kept, hooks = {}, []

    def widen(block, *_):
        kept[block] = [(p, p.data) for p in block.parameters()]
        for m in block.modules() if lora_into is not None else ():
            if isinstance(m, LoraLayer):
                w = m.get_base_layer().weight
                w.data = (w.data.float() + m.get_delta_weight("default").float()).to(lora_into)
            elif isinstance(m, (tool_tokens.RowOverrideEmbedding, tool_tokens.RowOverrideHead)):
                m.rows.data = m.rows.data.to(lora_into)
        for p in block.parameters():
            p.data = p.data.float()

    def restore(block, *_):
        for p, data in kept.pop(block):
            p.data = data

    for block in [core.get_input_embeddings(), *core.model.layers, core.model.norm, core.lm_head]:
        hooks += [block.register_forward_pre_hook(widen), block.register_forward_hook(restore)]
    try:
        if lora_into is None:
            yield
        else:
            with model.disable_adapter():
                yield
    finally:
        for h in hooks:
            h.remove()


def merge_checked(model) -> int:
    """Merge each LoRA layer and compare every weight with base + update. Only rounding may differ. Returns the layer count.

    The predictions alone do not show a small error: an update applied at 90 % strength passes that test."""
    import torch
    from peft.tuners.lora import LoraLayer
    n, wrong = 0, []
    for name, m in model.named_modules():
        if not isinstance(m, LoraLayer):
            continue
        w = m.get_base_layer().weight
        old, delta = w.data.float(), m.get_delta_weight("default").float()
        m.merge(safe_merge=True)
        f = torch.finfo(w.dtype)
        allowed = f.eps / 2 * (old.abs() + 2 * delta.abs()) + f.smallest_normal * f.eps
        bad = int(((w.data.float() - old - delta).abs() > 1.01 * allowed).sum())
        n += 1
        if bad:
            wrong.append((name, bad))
    if wrong or not n:
        sys.exit(f"MERGE CHECK FAILED: {len(wrong)} of {n} layers differ by more than rounding, e.g. {wrong[:3]}")
    return n


def logprobs(model, tok, texts):
    """Next-token log-probabilities at every position of all texts (right-padded: a causal model ignores later tokens)."""
    import torch
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    n = max(map(len, ids))
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([i + [0] * (n - len(i)) for i in ids]), use_cache=False).logits
    return torch.cat([out[k, :len(i)].float() for k, i in enumerate(ids)]).log_softmax(-1)


def compare(name, ref, other) -> tuple[float, float]:
    kl = (ref.exp() * (ref - other)).sum(-1)
    top = ref.topk(2).values
    diff = ref.argmax(-1) != other.argmax(-1)
    gaps = [round(g, 3) for g in (top[:, 0] - top[:, 1])[diff].tolist()]
    same = 1 - float(diff.float().mean())
    print(f"{name}: same top token {same:.4f} of {len(ref)} positions, mean KL {kl.mean():.6f}, max KL {kl.max():.4f}; "
          f"where the top token differs, the reference prefers its choice by {gaps} nats", flush=True)
    return same, float(kl.mean())


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16", help="dtype of the saved weights")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    if not tool_tokens.load_into(model, a.adapter):
        sys.exit("the adapter has no tool-token rows")
    texts = sample_texts()
    with exact(model):
        ref = logprobs(model, tok, texts)  # base + adapter, float32: the reference for everything below
    with exact(model), model.disable_adapter():  # the scale for the numbers below: how much the adapter itself changes
        compare("base without the LoRA update, computed in float32", ref, logprobs(model, tok, texts))
    compare("base + adapter, computed in bf16", ref, logprobs(model, tok, texts))
    for name, dtype in [("merged, not rounded", torch.float32), ("merged, rounded to bf16", torch.bfloat16),
                        ("merged, rounded to f16", torch.float16)]:
        with exact(model, lora_into=dtype):
            same, kl = compare(name + ", computed in float32", ref, logprobs(model, tok, texts))
        if dtype == torch.float32 and (same < 0.99 or kl > 1e-4):
            sys.exit("MERGE CHECK FAILED: the merge itself is wrong")  # no rounding is involved here

    for p in model.parameters():
        if p.dtype == torch.bfloat16:
            p.data = p.data.to(getattr(torch, a.dtype))
    tool_tokens.merge_into(model)
    print(f"every weight of {merge_checked(model)} merged layers equals base + update, up to rounding", flush=True)
    model = model.merge_and_unload()  # already merged: this only removes the wrappers
    with exact(model):
        same, kl = compare(f"the model to be saved ({a.dtype}), computed in float32", ref, logprobs(model, tok, texts))
    if same < 0.95 or kl > 0.01:
        sys.exit("MERGE CHECK FAILED")
    print("MERGE OK", flush=True)

    model.config.dtype = getattr(torch, a.dtype)
    model.generation_config.repetition_penalty = 1.0  # Bilge ships 1.1, which prevents stopping (log 011)
    model.save_pretrained(a.out, max_shard_size="5GB")
    tok.chat_template = (ROOT / "bilgetr/chat_template.jinja").read_text(encoding="utf-8")
    tok.save_pretrained(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
