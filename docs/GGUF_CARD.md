---
license: other
license_name: bilge-community-1.0
license_link: https://bilge.gov.tr/license
base_model: abdullahdogan/Sezgi-Bilge-9B-Instruct-TR
language:
  - tr
pipeline_tag: text-generation
tags:
  - gguf
  - llama.cpp
  - turkish
  - tool-calling
  - built-with-bilge
---

# Sezgi-Bilge-9B-Instruct-TR v0.3, GGUF

![Sezgi-Bilge-9B-Instruct-TR](assets/banner.png)

GGUF files of [Sezgi-Bilge-9B-Instruct-TR](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR), a Turkish chat and tool-calling model fine-tuned from TÜBİTAK BİLGEM's Bilge-9B-base. Results, training and weaknesses are on the main model card.

| File | Size | sha256 |
|---|---|---|
| `Sezgi-Bilge-9B-v0.3-Q8_0.gguf` | 9.6 GB | `735402b077901637994ac059c32e5669d61b935d7fc465e03e2a0e783f184767` |
| `Sezgi-Bilge-9B-v0.3-Q4_K_M.gguf` | 5.5 GB | `c9a67a0af3cb9063aa96fa844c3ac4a871be089d4459407444e39dd322089a76` |

The chat template (ChatML, with tools) and a repetition penalty of 1.0 are stored in the files. The tests on the main card used the unmerged model in 4-bit NF4; the quality loss of these files was not measured separately.

## Requirements

**llama.cpp from 2026-12-12 or later** (commit `65c49a2` or newer). Older builds, including release v1.1.1, do not know the Bilge tokenizer (`bilge` pre-tokenizer) and refuse the file. Tools that bundle an older llama.cpp have the same problem until they update.

```bash
llama-cli -m Sezgi-Bilge-9B-v0.3-Q4_K_M.gguf --jinja --repeat-penalty 1.0
llama-server -m Sezgi-Bilge-9B-v0.3-Q4_K_M.gguf --jinja --repeat-penalty 1.0
```

Keep the repetition penalty at 1.0: higher values made the model's Turkish degenerate in our tests. The web chat page of llama-server can send its own tool definitions with every message, which makes even "merhaba" a long prompt; switch those tools off if answers are slow or the model calls tools you did not give it.

## Türkçe

Bu depo, [Sezgi-Bilge-9B-Instruct-TR](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR) modelinin GGUF dosyalarını içerir. **2026-12-12 veya sonrasına ait bir llama.cpp sürümü gerekir** (`65c49a2` ya da daha yeni); v1.1.1 dahil eski sürümler Bilge tokenizer'ını tanımaz. Tekrar cezasını 1,0 tutun. Sonuçlar, eğitim ve zayıf yönler ana model kartında.

## License

Bilge Community License 1.0: <https://bilge.gov.tr/license>

**Built with Bilge.** This model is derived from Bilge-9B, developed by TÜBİTAK BİLGEM. It is not affiliated with or endorsed by TÜBİTAK or BİLGEM. *Bilge ile geliştirilmiştir.*
