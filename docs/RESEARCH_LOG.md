# Research log

A chronological record of every stage, finding and decision in this project. Each entry states the question, the method, the evidence, the decision taken and any open questions. This log is the primary source for the technical report.

| # | Date | Stage | Summary |
|---|---|---|---|
| [001](#001--license-naming-and-landscape-audit) | 2026-12-11 | Planning | License, naming and landscape audit |
| [002](#002--tokenizer-and-special-token-analysis) | 2026-12-11 | Chat template | Tokenizer and special-token analysis → ChatML |

---

## 001 · License, naming and landscape audit
**Date:** 2026-12-11 (the day the Bilge models were released) · **Stage:** Planning

**Question.** Can Bilge-9B-base legally be fine-tuned and released under the author's name? Which data sources are allowed? What already exists?

**Method.** I read the primary sources: [bilge.gov.tr/license](https://bilge.gov.tr/license) (Bilge Community License 1.0, plus the Trademark & Naming Policy v1.0, in force since 2026-12-01), [bilge.gov.tr/terms-of-use](https://bilge.gov.tr/terms-of-use/), and the [BILGEM-AI](https://huggingface.co/BILGEM-AI) Hugging Face organization.

**Findings.**
1. **License.** Bilge-9B-base uses the *Bilge Community License 1.0* (`bilge-community-1.0`), which is Apache-2.0 plus additional terms. It is *not* SPDX "Apache-2.0". Section 6 allows derivative works and their distribution.
2. **Attribution.** Every distribution, and every public product or service, must show "Built with Bilge" with a link to https://bilge.gov.tr/license, placed in the model card or documentation. "Bilge ile geliştirilmiştir" is an accepted Turkish alternative.
3. **Naming.** The name must start with the author's own name or brand, with "Bilge" only in second position. Permitted examples: `Acme-Bilge-Instruct-TR`, `Mahmut-Bilge-1B-Chat`. Forbidden examples: `Bilge-9B-Instruct-v2`, `Bilge-Vision`. The release must not imply endorsement by TÜBİTAK or BİLGEM.
4. **Training on outputs, conflicting terms.** License §7 allows using outputs to train any model, including a competing one. Terms of Use §4.1(o) prohibits systematically collecting outputs to train a competing model that imitates Bilge.
5. **The 27B models are Gemma-based** and fall under the *Gemma Terms of Use* plus Bilge's additional terms. Under the Gemma terms, models trained on Gemma outputs (distillation) may count as Gemma model derivatives. I have not yet re-checked this against the Gemma terms text.
6. **What exists.** The BILGEM-AI org lists 3 models: Bilge-9B-base, Bilge-gemma3-27b-translate and Bilge-embedding-1B. **No public 27B-it or instruct model** was found. The org publishes the eval sets ARC-Challenge-TR, GSM8K-TR, HellaSwag-TR and PIQA-TR. **No BFCL-TR** (Turkish tool-calling benchmark) was visible.
7. **Reported base scores** (from the model card): ARC-TR 54.35, GSM8K-TR 51.48, HellaSwag-TR 58.40, PIQA-TR 72.91, Avg 59.29.
8. **Competition.** On release day a community HF Space (`tamerkanak/turkce-sohbet-demo`) already uses Bilge-9B.

**Decisions.**
- Do **not** generate synthetic training data with the Gemma-based 27B models (findings 4 and 5).
- Do **not** use datasets that contain closed-model outputs (GPT, Claude and similar), including translated ones.
- Prefer human-written data with permissive licenses, translations of permissively licensed English function-calling data, and template-based synthetic tool-calling data.
- Release name follows the pattern `<Author>-Bilge-9B-Instruct-TR`.
- If no Turkish tool-calling benchmark exists, building one becomes a project contribution in its own right.

**Open questions.**
- Get the verbatim text of Gemma's "Model Derivatives" definition.
- Confirm whether BFCL-TR exists anywhere.
- Confirm Unsloth support for `transformers>=5` and the `qwen3` architecture at this size.

---

## 002 · Tokenizer and special-token analysis
**Date:** 2026-12-11 · **Stage:** Chat template

**Question.** Which chat format should the instruct model use? Which special tokens does the base model actually know?

**Method.**
- [`scripts/check_tokenizer.py`](../scripts/check_tokenizer.py) checks the config, special tokens and BOS/EOS behavior.
- [`scripts/probe_special_token_embeddings.py`](../scripts/probe_special_token_embeddings.py) reads individual rows of `embed_tokens` and `lm_head` with HTTP range requests on the safetensors shards, without downloading the full ~18 GB of weights. It compares the L2 norm of each special token's row with ordinary vocabulary tokens. A token whose norm stays at the reserved-token level was not trained.

**Findings.**
- Architecture: `qwen3`. Vocabulary: 144,000. Embeddings are not tied. No chat template ships with the tokenizer.
- BOS = `<|im_start|>` and is **added automatically** at encoding time. EOS = `<|im_end|>`. PAD = `<|pad|>`, separate from EOS.
- Turkish tokenization efficiency is about 4.2 characters per token on a sample sentence.

| ID | Token | Embedding norm | lm_head norm | Trained? |
|---|---|---|---|---|
| 0 | `<\|im_start\|>` | 1.71 | 3.07 | ✅ (document BOS) |
| 1 | `<\|im_end\|>` | 1.02 | 4.55 | ✅ (document EOS) |
| 2 | `<\|pad\|>` | 0.42 | 2.51 | ❌ barely |
| 3–5 | `<\|start_header_id\|>`, `<\|end_header_id\|>`, `<\|eot_id\|>` | 0.33–0.45 | ~2.5 | ❌ barely |
| 6–7 | `<tool_call>`, `</tool_call>` | 0.25 | 2.45 | ❌ (same as reserved) |
| 8–255 | `<\|bilge_reserved_special_token_N\|>` | 0.25 | 2.45 | ❌ |
| ref. | ordinary tokens (IDs 1000, 5000, 50000, 120000) | 1.64–2.30 | 4.13–5.87 | ✅ |

**Interpretation.**
- Only `<|im_start|>` and `<|im_end|>` received gradient signal in pretraining.
- The presence of Llama-3-style header tokens and `<tool_call>` suggests BİLGEM reserved them for a future instruct format, but they are effectively untrained in the base model.

**Decisions.**
- Use the **ChatML** format. Its delimiters are trained, and `<|im_end|>` is already the stop token. Full specification in [CHAT_TEMPLATE.md](CHAT_TEMPLATE.md).
- Tokenize rendered conversations with `add_special_tokens=False`, so the BOS token is not doubled.
- For tool calling, keep `<tool_call>`/`</tool_call>` and mean-initialize rows 6–7 of `embed_tokens` and `lm_head` before LoRA training. This is variant A.
- Planned ablations: B trains only rows 6–7 via PEFT `trainable_token_indices`; C uses plain-text JSON in a code fence instead of special tokens.

**Open questions.**
- Does the mean-initialized `<tool_call>` get emitted reliably after LoRA SFT? Measure it in the pilot run.
