# Sezgi-Bilge-9B-Instruct-TR

> Turning TÜBİTAK BİLGEM's **Bilge-9B-base** into an open Turkish chat and tool-calling assistant: data, training, evaluation and release, all in the open.

**Status:** 🚧 Work in progress (v0.1 in development)

> **Name:** the assistant is called **Sezgi** ("intuition"). Under the [Bilge naming policy](https://bilge.gov.tr/license), a derived model's name must start with the author's own name or brand, with "Bilge" only in second position, hence `Sezgi-Bilge-9B-Instruct-TR`.

## Motivation

TÜBİTAK BİLGEM released **Bilge-9B-base** as a base (pre-trained) model. It completes text but cannot follow instructions or hold a conversation. There is no open Turkish chat model of this size that runs on consumer hardware. This project fills that gap with:

1. **Supervised fine-tuning (SFT)** for Turkish instruction following and multi-turn chat.
2. **Tool calling:** producing structured function calls (JSON) for agentic use.
3. **Open evaluation:** reproducible Turkish benchmarks compared against the base model.
4. **Easy local use:** a GGUF release for llama.cpp and Ollama.

## Roadmap

- [x] Inspect the tokenizer and define the chat template ([docs/CHAT_TEMPLATE.md](docs/CHAT_TEMPLATE.md))
- [ ] Build the dataset (instruction and chat data plus tool-calling data), with a license audit for every source ([docs/DATA_LICENSES.md](docs/DATA_LICENSES.md))
- [ ] Run a QLoRA SFT pilot on a small subset
- [ ] Run full SFT (10–20k examples)
- [ ] Evaluate on ARC-TR, GSM8K-TR, HellaSwag-TR, PIQA-TR and tool calling
- [ ] Release on Hugging Face (adapter, merged weights and GGUF), plus a demo Space
- [ ] Write a technical report

## Repository layout

```
configs/   training & eval configs
data/      data-building scripts (raw data is NOT committed; see data/README.md)
train/     training code (QLoRA / SFT)
eval/      evaluation harness & result tables
scripts/   utilities (tokenizer checks, conversion, GGUF export)
docs/      research log, chat template, model card draft, data license audit
```

## Research log

Every stage, finding and decision is recorded in English in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) and in Turkish in [docs/tr/ARASTIRMA_GUNLUGU.md](docs/tr/ARASTIRMA_GUNLUGU.md). Every run is listed in [docs/experiments.csv](docs/experiments.csv). How the documentation is organized: [docs/README.md](docs/README.md).

## Results

_Coming soon._ Reference scores for the base model, as published by BİLGEM:

| Model | ARC-TR | GSM8K-TR | HellaSwag-TR | PIQA-TR | Avg |
|---|---|---|---|---|---|
| Bilge-9B-base | 54.35 | 51.48 | 58.40 | 72.91 | 59.29 |
| **This model** | – | – | – | – | – |

## License & attribution

- **Code** in this repository: [Apache-2.0](LICENSE).
- **Model weights** derived from Bilge-9B-base: [Bilge Community License 1.0](https://bilge.gov.tr/license).
- **Datasets**: see [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) for the license of each source.

**Built with Bilge**: https://bilge.gov.tr/license
This model is derived from Bilge-9B, developed by TÜBİTAK BİLGEM. This is an independent project. It is not affiliated with or endorsed by TÜBİTAK or BİLGEM.

---

### Türkçe özet

Bu proje, TÜBİTAK BİLGEM'in yayımladığı Bilge-9B-base modelini Türkçe sohbet edebilen ve araç çağırabilen (tool-calling) bir asistana dönüştürüyor. Veri, eğitim kodu, değerlendirme ve model açık olarak yayımlanacak. Bağımsız bir projedir. TÜBİTAK veya BİLGEM tarafından onaylanmamıştır. *Bilge ile geliştirilmiştir.*
