# Sezgi-Bilge-9B-Instruct-TR

> Turning TÜBİTAK BİLGEM's **Bilge-9B-base** into an open Turkish chat and tool-calling assistant: data, training, evaluation and release, all in the open.

**Status:** v0.3 released on 2026-12-16.

| | |
|---|---|
| Model (merged bf16 weights, LoRA adapter under `lora/`) | [abdullahdogan/Sezgi-Bilge-9B-Instruct-TR](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR) |
| GGUF Q8_0 and Q4_K_M for llama.cpp | [abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF) |
| Turkish tool-calling test (160 items, CC BY 4.0) | [abdullahdogan/turkish-tool-calling-test](https://huggingface.co/datasets/abdullahdogan/turkish-tool-calling-test) |
| Release notes | [docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md) |

> **Name:** the assistant is called **Sezgi** ("intuition"). Under the [Bilge naming policy](https://bilge.gov.tr/license), a derived model's name must start with the author's own name or brand, with "Bilge" only in second position, hence `Sezgi-Bilge-9B-Instruct-TR`.

## What it is

TÜBİTAK BİLGEM released **Bilge-9B-base** as a base (pre-trained) model. It completes text but does not follow instructions or hold a conversation. Sezgi adds:

1. **Instruction tuning (v0.2):** LoRA on 121,600 Turkish conversations from sources whose licenses and generators were checked.
2. **Preference training (v0.3):** DPO on the model's own answers, sorted into right and wrong by automatic checks.
3. **Tool calling:** structured function calls (JSON) for agent systems, including asking for a value instead of inventing it.
4. **Open evaluation:** the same Turkish benchmarks and tests for every model, with paired significance tests.
5. **Local use:** GGUF files for llama.cpp and tools built on it.

## Results

Kaggle T4, 4-bit NF4, greedy decoding, the same items for every model. Kıvılcım is another fine-tune of the same base model.

| Test | Base | v0.2 | **v0.3** | Kıvılcım |
|---|---|---|---|---|
| ARC-TR | 52.4 % | 63.1 % | **69.3 %** | 69.4 % |
| HellaSwag-TR | 47.4 % | 58.0 % | 60.5 % | 68.3 % |
| PIQA-TR | 62.2 % | 69.5 % | **73.2 %** | 69.0 % |
| GSM8K-TR | 55.5 % | 64.8 % | 61.5 % | 68.2 % |
| [Turkish tool test](https://huggingface.co/datasets/abdullahdogan/turkish-tool-calling-test) | 36.9 % | 69.4 % | 67.5 % | 43.8 % |
| Skill test (of 159) | 54 | 98 | 99 | 103 |

Details, p values and weaknesses: [model card](docs/MODEL_CARD.md) and [log 039](docs/RESEARCH_LOG.md). The base model's scores published by BİLGEM were measured another way and are not comparable with these.

## Roadmap

- [x] Inspect the tokenizer and define the chat template ([docs/CHAT_TEMPLATE.md](docs/CHAT_TEMPLATE.md))
- [x] Build the dataset with a license and generator audit for every source ([docs/DATA_LICENSES.md](docs/DATA_LICENSES.md))
- [x] Pilots, v0.1 and v0.2 instruction tuning
- [x] Turkish tool-calling test and own skill test
- [x] v0.3 preference training
- [x] Release on Hugging Face: merged weights, adapter and GGUF (2026-12-16)
- [ ] Demo Space
- [ ] Write a technical report

## Repository layout

```text
bilgetr/    chat format, tool tokens, test suites (the shared library)
scripts/    data building, training, evaluation, Kaggle and Colab jobs
notebooks/  generated Kaggle job notebooks
eval/       own tests: Turkish tool test and skill test
tests/      unit tests
docs/       research log, model card, data license audit, run results
data/       how the data is built (raw data is NOT committed; see data/README.md)
```

## Research log

Every stage, finding and decision, failures included, is recorded in English in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) and in Turkish in [docs/tr/ARASTIRMA_GUNLUGU.md](docs/tr/ARASTIRMA_GUNLUGU.md). Every run is listed in [docs/experiments.csv](docs/experiments.csv). How the documentation is organized: [docs/README.md](docs/README.md).

## License & attribution

- **Code** in this repository: [Apache-2.0](LICENSE).
- **Model weights** derived from Bilge-9B-base: [Bilge Community License 1.0](https://bilge.gov.tr/license).
- **Datasets**: see [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) for the license of each source.

**Built with Bilge**: <https://bilge.gov.tr/license>
This model is derived from Bilge-9B, developed by TÜBİTAK BİLGEM. This is an independent project. It is not affiliated with or endorsed by TÜBİTAK or BİLGEM.

---

### Türkçe özet

Bu proje, TÜBİTAK BİLGEM'in yayımladığı Bilge-9B-base modelini Türkçe sohbet edebilen ve araç çağırabilen bir asistana, Sezgi'ye dönüştürüyor. v0.3, 2026-12-16'da [Hugging Face'te](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR) yayımlandı ([GGUF](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF)): v0.2'ye göre ARC, HellaSwag ve PIQA'da anlamlı biçimde daha iyi; araç testinde ve beceri testinde aynı düzeyde, matematikte biraz geride (anlamlı değil). Ayrıntılar [Türkçe model kartında](docs/tr/MODEL_KARTI.md) ve [araştırma günlüğünde](docs/tr/ARASTIRMA_GUNLUGU.md). Bağımsız bir projedir; TÜBİTAK veya BİLGEM ile bağı yoktur ve onlar tarafından onaylanmamıştır. *Bilge ile geliştirilmiştir.*
