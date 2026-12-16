---
license: other
license_name: bilge-community-1.0
license_link: https://bilge.gov.tr/license
base_model: BILGEM-AI/Bilge-9B-base
language:
  - tr
datasets:
  - MarulAI/Marul-SFT-TR
  - openeurollm/EuroMultiSynth-Instruct
  - openai/gsm8k
  - CohereLabs/aya_dataset
  - atasoglu/turkish-tool-calling-10k
pipeline_tag: text-generation
library_name: transformers
tags:
  - turkish
  - instruct
  - tool-calling
  - function-calling
  - lora
  - dpo
  - built-with-bilge
---

# Sezgi-Bilge-9B-Instruct-TR v0.3

![Sezgi-Bilge-9B-Instruct-TR](assets/banner.png)

[Türkçe](tr/MODEL_KARTI.md)

Sezgi is a Turkish chat and tool-calling assistant. It is fine-tuned by Abdullah Doğan from TÜBİTAK BİLGEM's open base model [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base). It answers directly and does not write a separate thinking section.

Every step, including the failed attempts, is recorded in a bilingual research log: [English](https://github.com/AbdullahProgrammerX/bilge-9b-instruct-tr/blob/main/docs/RESEARCH_LOG.md), [Türkçe](https://github.com/AbdullahProgrammerX/bilge-9b-instruct-tr/blob/main/docs/tr/ARASTIRMA_GUNLUGU.md). Code: [GitHub](https://github.com/AbdullahProgrammerX/bilge-9b-instruct-tr).

## What v0.3 is

v0.3 is v0.2 plus a preference training (DPO) on v0.2's own answers. A program checked each answer (a rule kept or broken, a number right or wrong, a tool call with the right values or an invented one), so the right answer is the chosen side and the wrong one the rejected side.

Against v0.2, v0.3 is clearly better on ARC, HellaSwag and PIQA, mostly because it now answers multiple-choice questions with the letter, as asked. It keeps v0.2's large lead over Kıvılcım in tool calling. It is level with v0.2 on tools and on the skill test, and slightly lower on maths (not significant). Kıvılcım is still ahead on HellaSwag and GSM8K.

## Results

All models were run the same way: Kaggle T4, 4-bit NF4, greedy decoding, repetition penalty 1.0, the same items. The p values come from paired tests against v0.2 and are not corrected for the number of comparisons.

| Test | Items | Base | v0.2 | **v0.3** | Kıvılcım | v0.3 against v0.2 |
|---|---|---|---|---|---|---|
| ARC-TR | 1,172 | 52.4 % | 63.1 % | **69.3 %** | 69.4 % | +6.2, p < 0.001 |
| HellaSwag-TR | 1,554 | 47.4 % | 58.0 % | **60.5 %** | 68.3 % | +2.4, p = 0.005 |
| PIQA-TR | 1,838 | 62.2 % | 69.5 % | **73.2 %** | 69.0 % | +3.7, p < 0.001 |
| GSM8K-TR | 400 | 55.5 % | 64.8 % | **61.5 %** | 68.2 % | −3.2, p = 0.09 |
| Turkish tool test | 160 | 36.9 % | 69.4 % | **67.5 %** | 43.8 % | −1.9, p = 0.61 |
| Skill test, checkable part | 159 | 54 | 98 | **99** | 103 | 10 won, 9 lost, p = 1.0 |

Kıvılcım is [merterbak/Kivilcim-Bilge-9B-Instruct-TR](https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR), another fine-tune of the same base model, revision `18219d3c`.

- **ARC, HellaSwag, PIQA, GSM8K:** BİLGEM's Turkish versions. Our numbers come from our own setup and are not comparable with numbers measured another way.
- **Turkish tool test:** 160 items written for this project, published as the dataset [turkish-tool-calling-test](https://huggingface.co/datasets/abdullahdogan/turkish-tool-calling-test) with a stand-alone scorer. It checks complete requests, two calls, requests that need no tool, answers after a tool result, and requests with a missing value, where the right answer is to ask.
- **Skill test:** 329 Turkish questions fixed before v0.2 existed. 159 of them can be checked by a program; the count is of questions where every check passes.

**The tests are no longer untouched.** The preference data was built after looking at errors in these tests. No test question went into training, but v0.3 is not an independent measurement on them.

## Intended use

- A Turkish chat assistant for writing, explaining and answering questions.
- Tool calls for agent systems, where a person or a program confirms a call before it is executed.

## Weaknesses

- **It often invents a value that the user did not give, instead of asking.** In the tool test it asks in only 14 of 50 such requests. Never execute a call, such as a payment or a booking, without confirmation.
- Multi-step arithmetic is often wrong (GSM8K-TR 61.5 %).
- Some long answers repeat themselves until the length limit: 20 of 400 GSM8K answers, 9 of 329 skill-test answers.
- In HellaSwag it chooses option A in 51 % of the items, more often than A is right.
- It can produce wrong, biased or unsafe text. Do not use it as the only basis for legal, medical, financial, hiring or educational decisions. Political and historical statements are not authoritative.

## Use

Chat format: ChatML (`<|im_start|>` … `<|im_end|>`); the chat template ships with the tokenizer. Use a repetition penalty of 1.0: higher values made the model's Turkish degenerate in our tests.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "abdullahdogan/Sezgi-Bilge-9B-Instruct-TR"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Kısa bir kış şiiri yazar mısın?"}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=512, do_sample=False, repetition_penalty=1.0)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

**Tools.** Pass the tools with `tools=[...]` (JSON schema). The model answers with

```text
<tool_call>
{"name": "kargo_takip", "arguments": {"takip_no": "123456789"}}
</tool_call>
```

and reads the result from a message with the role `tool`.

**GGUF.** Q8_0 and Q4_K_M files are in [abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF). They need a llama.cpp build from 2026-12-12 or later, which knows the Bilge tokenizer; release v1.1.1 does not.

## Training

**Stage 1, instruction tuning (v0.2).** LoRA r=64 on the unquantized bf16 base, with the embedding and output rows of `<tool_call>` and `</tool_call>` trained as well. One epoch over 121,600 conversations (72.4 million tokens), 3,800 steps, one A100 80 GB, 8.6 hours.

| Source | Conversations | License |
|---|---|---|
| [MarulAI/Marul-SFT-TR](https://huggingface.co/datasets/MarulAI/Marul-SFT-TR), by Ahmet Karakuş (Marul AI) | 90,904 | Apache-2.0 + NOTICE |
| [openeurollm/EuroMultiSynth-Instruct](https://huggingface.co/datasets/openeurollm/EuroMultiSynth-Instruct) (Turkish) | 18,938 | Apache-2.0 |
| Our translation of [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (train), by Gemma 4 26B, checked against the original | 6,803 | MIT |
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Turkish) | 3,682 | Apache-2.0 |
| [atasoglu/turkish-tool-calling-10k](https://huggingface.co/datasets/atasoglu/turkish-tool-calling-10k), only rows whose calls can be checked | 1,049 | MIT |
| Identity conversations (name, developer, base model) | 224 | own |

Of the EuroMultiSynth rows, 4,133 are maths and 2,925 have a checkable rule added to the question. No data written by closed models (GPT, Claude, Gemini) or by Llama or Gemma 1–3 was used; every source is listed in [DATA_LICENSES.md](https://github.com/AbdullahProgrammerX/bilge-9b-instruct-tr/blob/main/docs/DATA_LICENSES.md).

**Stage 2, preference training (v0.3).** DPO with beta 0.1, learning rate 1e-5, an SFT term of weight 0.1, LoRA continuing the same adapter, one A100. The prompts come from a pool of 5,000 whose answers a program can check; 491 are held out for choosing a save.

1. 2,807 pairs, 176 steps, v0.2 as reference. The rejected answers are v0.2's own wrong answers, plus the wrong answers of an earlier attempt on tool calls and maths.
2. 394 tool pairs, 25 steps, the save from step 176 as start and reference. Half push towards calling when a request is complete, half push away from calling when a value is missing or no tool fits.

Rule for the release, fixed before training: no group of the held-out prompts may fall more than two right answers below v0.2. Two earlier attempts broke this rule (one stopped calling tools, one invented values) and were not released.

## Files

- Merged bf16 weights (this repository, root folder)
- `lora/`: the LoRA adapter and `tool_tokens.safetensors` (the trained `<tool_call>` rows). Loading it needs the rows as well; see `bilgetr/tool_tokens.py` on GitHub.
- GGUF Q8_0 and Q4_K_M: [abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF)

## License

Bilge Community License 1.0: https://bilge.gov.tr/license

**Built with Bilge.** This model is derived from Bilge-9B, developed by TÜBİTAK BİLGEM. It is not affiliated with or endorsed by TÜBİTAK or BİLGEM.

*Bilge ile geliştirilmiştir.*

## Citation

```bibtex
@misc{dogan2026sezgi,
  title  = {Sezgi-Bilge-9B-Instruct-TR},
  author = {Doğan, Abdullah},
  year   = {2026},
  url    = {https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR}
}
```
