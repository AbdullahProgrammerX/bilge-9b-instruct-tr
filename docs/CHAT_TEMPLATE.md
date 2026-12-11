# Chat template design

## Tokenizer findings (Bilge-9B-base, checked 2026-12-11)

These come from `scripts/check_tokenizer.py` and `scripts/probe_special_token_embeddings.py`.

- Architecture: `qwen3`. Vocabulary size: 144,000. Embeddings are not tied (`lm_head` is separate).
- No `chat_template` ships with the tokenizer.
- The tokenizer **adds `<|im_start|>` as BOS automatically**. `eos = <|im_end|>`, `pad = <|pad|>`. Pad is a separate token from EOS, which is good.
- Turkish efficiency is about 4.2 characters per token on a sample sentence.

| ID | Token | Embedding norm | lm_head norm | Trained during pretraining? |
|---|---|---|---|---|
| 0 | `<\|im_start\|>` | 1.71 | 3.07 | ✅ yes (document BOS) |
| 1 | `<\|im_end\|>` | 1.02 | 4.55 | ✅ yes (document EOS) |
| 2 | `<\|pad\|>` | 0.42 | 2.51 | ❌ barely |
| 3–5 | `<\|start_header_id\|>`, `<\|end_header_id\|>`, `<\|eot_id\|>` | 0.33–0.45 | ~2.5 | ❌ barely |
| 6–7 | `<tool_call>`, `</tool_call>` | 0.25 | 2.45 | ❌ no (same as reserved) |
| 8–255 | `<\|bilge_reserved_special_token_N\|>` | 0.25 | 2.45 | ❌ no |
| ref. | ordinary tokens | 1.6–2.3 | 4.1–5.9 | ✅ |

## Decision: ChatML

```
<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{user}<|im_end|>
<|im_start|>assistant
{assistant}<|im_end|>
```

- `<|im_start|>` and `<|im_end|>` are the only trained special tokens. The Llama-3-style header tokens (3–5) are effectively untrained.
- `<|im_end|>` is already the pretraining EOS, so the model knows how to stop on it.
- **Pitfall:** the tokenizer adds `<|im_start|>` as BOS automatically. Tokenize rendered templates with `add_special_tokens=False` so you don't get a doubled `<|im_start|>`.
- Train on assistant turns only. Mask the system, user and tool turns in the loss.

## Tool calling

The model's tool call goes inside the assistant turn:

```
<|im_start|>assistant
<tool_call>
{"name": "kargo_takip", "arguments": {"takip_no": "123456789"}}
</tool_call><|im_end|>
<|im_start|>tool
{"durum": "Dağıtımda", "tahmini_teslim": "2026-12-13"}<|im_end|>
<|im_start|>assistant
Kargonuz şu an dağıtımda, 13 Aralık'ta teslim edilmesi bekleniyor.<|im_end|>
```

- `<tool_call>` and `</tool_call>` are **untrained** (IDs 6–7). With LoRA alone, the embedding and lm_head rows do not change. Options:
  - **A (v0.1 default):** before training, re-initialize rows 6–7 of `embed_tokens` and `lm_head` to the mean of the trained token rows. Unsloth's `fix_untrained_tokens` does something similar. Then let LoRA learn to emit them.
  - **B (ablation):** also train only those rows, using `trainable_token_indices` in recent PEFT versions. This is cheap, unlike training the full 144k×4096 matrices.
  - **C (ablation):** plain-text JSON in a code fence, with no special tokens.
  - Comparing A, B and C on the tool-calling benchmark makes a good section for the technical report.
- Tool results use a separate `tool` role, so no `<tool_response>` token is needed.
- Tool definitions go in the system prompt as a JSON schema list.
