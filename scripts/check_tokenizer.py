"""Inspect the Bilge-9B-base tokenizer: special tokens, chat-template support.

Prerequisites:
  1. Accept the license at https://huggingface.co/BILGEM-AI/Bilge-9B-base
  2. Log in with `huggingface-cli login` (or set the HF_TOKEN env var).

Usage:
  python scripts/check_tokenizer.py
"""

from transformers import AutoConfig, AutoTokenizer

MODEL_ID = "BILGEM-AI/Bilge-9B-base"
CHATML_TOKENS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
TOOL_TOKENS = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]
THINK_TOKENS = ["<think>", "</think>"]


def main() -> None:
    config = AutoConfig.from_pretrained(MODEL_ID)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    print(f"model_type       : {config.model_type}")
    print(f"vocab_size (cfg) : {config.vocab_size}")
    print(f"len(tokenizer)   : {len(tok)}")
    print(f"bos / eos / pad  : {tok.bos_token!r} / {tok.eos_token!r} / {tok.pad_token!r}")
    print(f"has chat_template: {tok.chat_template is not None}")
    print(f"special tokens   : {tok.all_special_tokens}")

    vocab = tok.get_vocab()
    for group_name, group in [("ChatML", CHATML_TOKENS), ("Tool", TOOL_TOKENS), ("Think", THINK_TOKENS)]:
        print(f"\n[{group_name}]")
        for t in group:
            tid = vocab.get(t)
            single = tid is not None and len(tok.encode(t, add_special_tokens=False)) == 1
            print(f"  {t:<18} id={tid!s:<8} single_token={single}")

    sample = "Türkiye'nin başkenti Ankara'dır. Kargo takip numaram 123456789."
    ids = tok.encode(sample, add_special_tokens=False)
    print(f"\nSample: {len(sample)} chars -> {len(ids)} tokens ({len(sample) / len(ids):.2f} chars/token)")


if __name__ == "__main__":
    main()
