# Data license audit

Every data source used in training or evaluation must have an entry here **before** it is used. This version was audited on 2026-12-11; the full method is in [RESEARCH_LOG.md, entry 003](RESEARCH_LOG.md#003--dataset-and-license-audit). The raw scan of 389 datasets is in [dataset_scan_2026-12-11.csv](dataset_scan_2026-12-11.csv).

## Teacher model policy (provenance rule)

A dataset is only as clean as the models that wrote it. Its license tag covers the dataset itself, not the terms of the models that generated or translated it.

| Generator model | Terms | Usable for our training data? |
|---|---|---|
| GPT-* / ChatGPT, Claude, Gemini (closed APIs) | Terms of service restrict training competing models | ❌ |
| Llama 3.1+ | License requires derived model names to **start with "Llama"**, which conflicts with the Bilge naming policy (author name first) | ❌ |
| Gemma 1–3 (including the Gemma-based Bilge-27B models) | Gemma Terms of Use: models trained on outputs may count as "Model Derivatives" | ❌ |
| Gemma 4 | Apache-2.0 | ✅ |
| Qwen3 / Qwen3.5 / Qwen3.6 | Apache-2.0 | ✅ |
| DeepSeek V3.x / R1 | MIT | ✅ |
| Snowflake Arctic, Mixtral (Apache releases), gpt-oss | Apache-2.0 | ✅ |
| Kimi-K2 | Modified MIT (attribution only above a large-scale usage threshold) | ✅ |
| Undisclosed ("LLM services", no model named) | Unknown | ❌ until the authors confirm |

## Instruction / chat data (Turkish)

| Source | License | Turkish rows | Written by | Verdict | Notes |
|---|---|---|---|---|---|
| [openeurollm/EuroMultiSynth-Instruct](https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct) (`tr`) | Apache-2.0 | 236,352 | Gemma-4-31B-it (writer) + Qwen3.6-27B (judge, 0–10) | ✅ **Primary** | Written natively in Turkish, not translated. Filter on judge score. |
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Turkish) | Apache-2.0 | 4,046 | **Humans** (native annotators) | ✅ **Use all** | Small but human-written and culturally Turkish. |
| [barandinho/turkish-reasoning-distilled-sft](https://huggingface.co/datasets/barandinho/turkish-reasoning-distilled-sft) | Apache-2.0 | 1.36M | Qwen3.5-27B finetune + DeepSeek-V3.2 | ⚠️ Subsets only | `dapo_math_*` and `openthoughts_*` look clean. Check the prompt sources of `acecode`, `systemchat` and `ifeval`. Long reasoning traces; v0.2 candidate. |
| [MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR) | Apache-2.0 + NOTICE (attribution) | 99,847 | Undisclosed; **strong indirect evidence for DeepSeek** (same author's earlier synthetic set documented as DeepSeek V4 Flash); no identity leaks in 99.8k rows | ✅ **Included (accepted risk, log 005)**; provenance question sent to the author | Best Turkish multi-turn and tool data found. 56k rows mention "Yedikule" (system prompts), so rename them; drop the ~2.4% identity rows. Credit "Marul-SFT-TR by Ahmet Karakuş (Marul AI)". Removable with `--no-marul`. See logs 004 and 005. |
| [AlicanKiraz0/Turkce-Atlas-Instruct](https://huggingface.co/datasets/AlicanKiraz0/Turkce-Atlas-Instruct) | MIT | 336,146 | Undisclosed. The same author's Turkish-SFT-Dataset-v1.0 is documented as 30% **Claude Opus/Sonnet** | ❌ | High risk. The card itself recommends legal review before commercial use. See log 004. |
| [NovusResearch/gsm8k-Translated-TR](https://huggingface.co/datasets/NovusResearch/gsm8k-Translated-TR) | MIT | 7,473 (train) | Humans (English original by OpenAI's contractors); **translator undisclosed** | ❌ | Rejected on 2026-12-12 (log 026). BİLGEM's GSM8K-TR names its translation models, but its card restricts it to evaluation. |
| Our own translation of [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | MIT | 7,473 (train) | Humans (English original by OpenAI's contractors); translated by Gemma 4 26B (Apache-2.0) | ✅ | 6,803 rows pass the filters (log 029); in the v0.2 training data, approved by the author on 2026-12-13. |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Apache-2.0 | 37 messages | Humans | – | Too little Turkish to matter. |
| [turkish-nlp-suite/InstrucTurca](https://huggingface.co/datasets/turkish-nlp-suite/InstrucTurca) | CC-BY-SA-4.0 | ~2.6M | Translated by Arctic (Apache) **from OpenOrca, tiny-codes, Open-Platypus…** | ❌ | The source sets contain GPT outputs. The translator's license does not clean the source. |
| [SoAp9035/everyday-conversations-tur](https://huggingface.co/datasets/SoAp9035/everyday-conversations-tur) | Apache-2.0 | ~2k | Derived from a Llama-3.1 dataset | ❌ | Llama naming clause. |
| [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | Apache-2.0 | (EN) | Llama-3.1-405B/70B | ❌ | Llama naming clause. |
| [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | ODC-BY | (EN) | Mixed, includes GPT-4 | ❌ | |
| [MercanAI/turkce-sft-qa-3.7m](https://huggingface.co/datasets/MercanAI/turkce-sft-qa-3.7m) | CC-BY-SA-4.0 | 3.7M | Compilation, includes GPT-4 data | ❌ | |
| [tascib/turkish-instruction](https://huggingface.co/datasets/tascib/turkish-instruction) | CC-BY-SA-4.0 | – | Includes openhermes_tr (GPT-4) | ❌ | |
| [emre/stanford-alpaca-cleaned-turkish-translated](https://huggingface.co/datasets/emre/stanford-alpaca-cleaned-turkish-translated) | AFL-3.0 | – | Alpaca + GPT-4-LLM | ❌ | |
| [cisimcik/turkish-chat-max-25k](https://huggingface.co/datasets/cisimcik/turkish-chat-max-25k) | Apache-2.0 | 24,543 | "Third-party LLM services" (undisclosed); no identity leaks | ⏸️ Low priority | Mostly short-answer tasks; only 921 tool rows. Marul covers the same ground. |
| [serhatkagans/turkish-chat-sft-v4](https://huggingface.co/datasets/serhatkagans/turkish-chat-sft-v4) | Apache-2.0 | 17k | **Undisclosed** ("LLMs") | ❌ | |

## Tool-calling data

| Source | License | Rows | Written by | Verdict | Notes |
|---|---|---|---|---|---|
| [atasoglu/turkish-tool-calling-10k](https://huggingface.co/datasets/atasoglu/turkish-tool-calling-10k) | MIT | 10,875 | Qwen3-235B-A22B-2507 (generator, caller, judge) | ✅ **Primary (TR)** | Validate the JSON and arguments against the schemas. |
| [Agent-Ark/Toucan-1.5M](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M) | Apache-2.0 | 1.19M (EN) | Qwen3-32B, Kimi-K2 | ✅ Translation source | Real MCP servers, multi-turn. Translate the natural-language fields only, never the tool names or arguments. |
| [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call) | CC-BY-4.0 | 28k (EN) | Generator not stated on the card | ⚠️ Check the paper | Teaches *when not* to call a tool (ask, refuse). Valuable. |
| [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | Apache-2.0 | (EN) | Generator not stated on the card | ⚠️ Check the paper | |
| [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | CC-BY-4.0 + "research purposes only" | 60k (EN) | DeepSeek-V2 + Mixtral-8x22B | ⚠️ Ablation only | The license tag and the card's research-only notice conflict. Not in the release data. |
| [atasoglu/turkish-function-calling-20k](https://huggingface.co/datasets/atasoglu/turkish-function-calling-20k) | MIT | 20k | **Undisclosed** | ⏸️ | |
| [bilalabic/turkish-tool-calling](https://huggingface.co/datasets/bilalabic/turkish-tool-calling) | CC-BY-4.0 | 56k | xLAM part translated with the **OpenAI API** | ❌ | The author's own card says it is not for commercial use. |
| [canbingol/turkish-conversational-tool-call](https://huggingface.co/datasets/canbingol/turkish-conversational-tool-call) | Apache-2.0 | 1.1k | – | ❌ | The author reports the data is "overly synthetic" and gave no gains. |
| [NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1), [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | Apache-2.0 | (EN) | Undisclosed / no card | ❌ | |

## Evaluation data

| Source | License | Use |
|---|---|---|
| BILGEM-AI ARC-Challenge-TR, GSM8K-TR, HellaSwag-TR, PIQA-TR | see each card | Comparison with the base model's reported scores |
| Turkish tool-calling benchmark | – | **None exists.** We will build one (see entry 003). |

## Rules

1. Use no data written by closed models (GPT, Claude, Gemini), directly or through translation.
2. Use no data written by Llama 3.x (naming clause) or Gemma 1–3, including the Bilge-27B models.
3. A translation inherits the provenance of its source. Check the source datasets too, not only the translator.
4. An undisclosed generator means **excluded**, unless the authors confirm the generator in writing.
5. Our own synthetic data must use an Apache- or MIT-licensed teacher (Qwen3.x, Gemma 4, DeepSeek, gpt-oss), and the teacher is recorded per row.
6. The released dataset's license must be compatible with its most restrictive source: Apache-2.0 + MIT + CC-BY-4.0 means attribution is required.
