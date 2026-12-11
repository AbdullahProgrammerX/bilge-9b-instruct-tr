---
license: other
license_name: bilge-community-1.0
license_link: https://bilge.gov.tr/license
base_model: BILGEM-AI/Bilge-9B-base
language:
  - tr
  - en
pipeline_tag: text-generation
tags:
  - turkish
  - instruct
  - tool-calling
  - function-calling
  - qlora
  - built-with-bilge
---

# <YOUR-NAME>-Bilge-9B-Instruct-TR (draft)

> Naming policy: the name must start with your own name or brand, and "Bilge" may appear only in second position. See https://bilge.gov.tr/license.

A Turkish instruction-following and tool-calling model, fine-tuned from [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) with QLoRA SFT.

## Intended use
- Turkish chat assistant
- Structured function or tool calls for agent systems

## Limitations
- SFT only, with no preference optimization or RLHF. The model may produce incorrect, biased or unsafe output.
- It is an AI system. Do not use it as the sole basis for legal, medical, financial, hiring or educational decisions.
- Political and historical outputs are not authoritative.

## Training
- Method: QLoRA (4-bit), _hyperparameters TBD_
- Data: _TBD_. See DATA_LICENSES.md
- Hardware: _TBD_

## Evaluation
| Model | ARC-TR | GSM8K-TR | HellaSwag-TR | PIQA-TR | Tool calling |
|---|---|---|---|---|---|
| Bilge-9B-base | 54.35 | 51.48 | 58.40 | 72.91 | – |
| This model | | | | | |

## Chat template
ChatML (`<|im_start|>` / `<|im_end|>`). See CHAT_TEMPLATE.md for details.

## License
Bilge Community License 1.0: https://bilge.gov.tr/license

**Built with Bilge**: https://bilge.gov.tr/license
This model is derived from Bilge-9B, developed by TÜBİTAK BİLGEM. It is not affiliated with or endorsed by TÜBİTAK or BİLGEM.
*Bilge ile geliştirilmiştir.*
