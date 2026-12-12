# Technical report / paper outline · Teknik rapor / makale taslağı

Living skeleton for the final write-up. Each section lists the log entries and artifacts it draws on. The findings ledger at the end is the list of citable claims, each with its evidence and status.

Nihai yazım için yaşayan iskelet. Her bölüm dayandığı günlük kayıtlarını ve çıktıları listeler. Sondaki bulgu defteri, kanıtı ve durumu ile birlikte atıf yapılabilir iddiaların listesidir.

**Working title · Çalışma başlığı:** *Sezgi: Low-Budget Turkish Instruction and Tool-Calling Tuning of Bilge-9B* · *Sezgi: Bilge-9B'nin Düşük Bütçeyle Türkçe Talimat ve Araç Çağırma İnce Ayarı*

**Target venues · Hedef yayın yerleri (to decide):** arXiv technical report; Turkish NLP workshop (e.g. SIGTURK); SIU (Sinyal İşleme ve İletişim Uygulamaları Kurultayı); HF blog.

## 1. Introduction · Giriş
- Gap: Bilge-9B-base is a base model; no open Turkish chat/tool model of this size. → 001
- Contributions (draft):
  1. An open Turkish chat and tool-calling model built with consumer/free hardware (2×T4) only.
  2. A provenance-audited Turkish SFT mix and a reproducible pipeline (license and generator rules). → 003, 004, 005, 006
  3. Analysis of the base model: DeepSeek identity and chat transcripts in pretraining; untrained special tokens. → 002, 010, 011
  4. Practical findings for T4 training of a bf16 model: fp16 is safe, sparse-logit loss, DDP. → 008, 010
  5. (planned) A Turkish tool-calling benchmark. → 001, 003

## 2. Related work · İlgili çalışmalar
- Turkish LLMs and instruct datasets (Marul, Atlas, EuroMultiSynth, Aya, turkish-tool-calling-10k). → 003, 004
- Tool calling (BFCL, Toucan, translated BFCL e.g. OpenJAI Thai). → 003
- QLoRA, PEFT, special-token training. → 002, 011

## 3. Base model analysis · Temel model analizi
- Tokenizer, special-token embedding norms (table). → 002
- Self-identity as DeepSeek, R1-style traces, ChatML leakage. → 010, 011 · runs: diag1, diag2

## 4. Data · Veri
- Audit method and teacher-model policy. → 003, DATA_LICENSES.md
- Provenance investigation and the Marul decision. → 004, 005
- Pipeline: conversion, persona rename, validation, dedup, token stats (table). → 006 · data_stats_v0.1.json
- Decontamination against BILGEM eval sets. → 007 · decontamination_v0.1.json
- Identity set. → 011, 012

## 5. Training · Eğitim
- QLoRA setup, ChatML, assistant-only loss. → 007
- Systems: DDP on 2×T4, logits at trained positions only, throughput and memory (table). → 008, 009
- Trainable tool-token rows (method + why not PEFT trainable_token_indices). → 011
- Final v0.1 run (TBD).

## 6. Evaluation · Değerlendirme
- ARC-TR, GSM8K-TR, HellaSwag-TR, PIQA-TR vs base (TBD).
- Tool calling: tag emission, JSON validity, argument accuracy, hallucinated arguments (TBD).
- Identity and stopping behavior (TBD).
- Ablations: with/without Marul, tool-token variants (TBD).

## 7. Inference pitfalls · Çıkarım tuzakları
- repetition_penalty 1.1 in generation_config breaks greedy output (table: stop rate 0/6 vs 5/6). → 011 · diag2

## 8. Limitations and ethics · Sınırlılıklar ve etik
- Marul generator undisclosed; residual risk. → 004, 005
- n-gram decontamination only finds verbatim overlap. → 007
- SFT only, no preference tuning.

## Planned tables and figures · Planlanan tablo ve şekiller
| # | Content | Source |
|---|---|---|
| T1 | Special-token embedding norms | 002 |
| T2 | Data mix and token statistics | 006, data_stats_v0.1.json |
| T3 | Pilot systems metrics (tok/s, memory, loss) | 009, runs/pilot_summary.json |
| T4 | Precision diagnosis (fp16/fp32/bf16) | 010, runs/diag1 |
| T5 | Repetition penalty effect | 011, runs/diag2 |
| T6 | Benchmark results vs base | TBD |
| T7 | Tool-calling results | TBD |
| F1 | Training/eval loss curves | runs/*/summary.json (log_history) |
| F2 | Max activation per layer, fp16 vs fp32 | runs/diag1 |

## Findings ledger · Bulgu defteri
Status: ✅ confirmed by a run · 🟡 indicated, needs more evidence · ⏳ pending

| # | Finding (EN) | Bulgu (TR) | Evidence | Status |
|---|---|---|---|---|
| F01 | Only `<|im_start|>`/`<|im_end|>` are trained among Bilge's special tokens; `<tool_call>` rows equal reserved tokens. | Bilge'nin özel tokenlarından yalnızca `<|im_start|>`/`<|im_end|>` eğitilmiş; `<tool_call>` satırları rezerve tokenlarla aynı. | 002 | ✅ |
| F02 | A permissive license tag does not imply clean provenance; many Turkish sets are closed-model outputs. | İzinli lisans etiketi temiz köken anlamına gelmiyor; birçok Türkçe set kapalı model çıktısı. | 003, dataset_scan csv | ✅ |
| F03 | HellaSwag-TR contexts overlap verbatim with human-written Aya answers (5 rows, 23 items). | HellaSwag-TR bağlamları insan yazımı Aya cevaplarıyla birebir örtüşüyor (5 satır, 23 öğe). | 007, decontamination_v0.1.json | ✅ |
| F04 | QLoRA of a bf16-pretrained 9B model is numerically safe in fp16 on T4 (loss equal to fp32 to 4 decimals; peak activation ≈ 32.4k < 65,504). | bf16 ile ön eğitilmiş 9B modelin QLoRA'sı T4'te fp16 ile sayısal olarak güvenli. | 010, runs/diag1 | ✅ |
| F05 | Computing logits only at trained positions removes the 144k-vocab logit memory and was 2.6× faster on CPU, with identical loss. | Logitleri yalnızca eğitilen konumlarda hesaplamak bellek sorununu çözüyor, kayıp birebir aynı. | 008 | ✅ |
| F06 | Bilge-9B-base identifies itself as DeepSeek (incl. Chinese self-description) and emits R1-style traces and ChatML turns: its pretraining contains DeepSeek chat transcripts. | Bilge-9B-base kendini DeepSeek olarak tanıtıyor ve R1 tarzı izler ile ChatML turları üretiyor: ön eğitim verisinde DeepSeek sohbet dökümleri var. | 010, 011, runs/diag1-2 | ✅ (behavioral) |
| F07 | Bilge's default `repetition_penalty: 1.1` is applied by `generate()` even in greedy mode and prevents stopping (0/6 vs 5/6). | Bilge'nin varsayılan tekrar cezası açgözlü çözümlemede de uygulanıyor ve modelin durmasını engelliyor. | 011, runs/diag2; also published independently by others, no priority claim (016) | ✅ |
| F08 | Mean-initialized but frozen `<tool_call>` rows are not emitted after LoRA SFT: correct JSON, missing tags. | Ortalama ile başlatılıp dondurulan `<tool_call>` satırları LoRA sonrası üretilmiyor. | 011, runs/diag2 | ✅ |
| F09 | Trainable tool-token rows make the model emit `<tool_call>`. | Eğitilebilir araç tokenı satırları modelin `<tool_call>` üretmesini sağlıyor. | 014, runs/pilot2 (`<tool_call>` top-1 25 % → 92 %) | ✅ |
| F10 | A 226-conversation template identity set overrides the base model's DeepSeek identity. | 226 sohbetlik şablon kimlik seti temel modelin DeepSeek kimliğini bastırıyor. | 014, runs/pilot2 | ✅ (pilot scale) |
| F11 | 2×T4 DDP reaches 380 tok/s (7.3 h per 10M tokens) at 10 GB/GPU. | 2×T4 DDP ile 380 token/s, GPU başına 10 GB. | 009 | ✅ |
| F12 | Template errors are copied verbatim: one first-person verb in one identity answer made the model speak as its developer. Identity templates need a voice check. | Şablon hataları birebir kopyalanıyor: tek bir kimlik cevabındaki birinci şahıs fiili, modelin geliştiricinin ağzından konuşmasına yol açtı. | 014 | ✅ |
| F13 | The cleaned pool has no near-duplicate Marul, EuroMultiSynth or Tool10k conversations (word 5-gram Jaccard ≥ 0.7); only Aya and the repeated identity set do. | Temizlenmiş havuzda Marul, EuroMultiSynth ve Tool10k için neredeyse kopya sohbet yok; yalnızca Aya ve bilerek tekrarlanan kimlik setinde var. | 016, runs/v01/duplicates_d04.json | ✅ |
| F14 | Tool10k reference calls often contain argument values the user never gave (74 % of conversations, lexical upper bound; mostly invented data in the examples read). | Tool10k referans çağrıları çoğu kez kullanıcının vermediği argüman değerleri içeriyor (sohbetlerin %74'ü, sözcük düzeyinde üst sınır; okunan örneklerde çoğu uydurma veri). | 018, measure_ungrounded_args.py | ✅ data; effect on the model not proven |
| F15 | In our zero-shot chat setup v0.1 beats the base model by 8–13 points, but the GSM8K gain falls to +3.8 (p = 0.20) when the base model's first answer is scored: much of it is stopping and format. | Örneksiz sohbet düzeneğimizde v0.1 temel modeli 8–13 puan geçiyor; ancak temel modelin ilk cevabı puanlanınca GSM8K kazancı +3,8'e iniyor (p = 0,20): önemli kısmı durma ve biçim. | 021, runs/colab_main | ✅ setup-specific; few-shot check pending |
| F16 | v0.1 (11.9M tokens) shows no measurable difference from Mert-Bilge (≈53M) on ARC, PIQA and GSM8K, and is 8.2 points behind on HellaSwag. | v0.1 (11,9M token) ARC, PIQA ve GSM8K'de Mert-Bilge'den (≈53M) ölçülebilir biçimde farklı değil, HellaSwag'da 8,2 puan geride. | 021, runs/colab_main | ✅ cause of the gap unknown |
| F17 | Resuming a run with bitsandbytes' paged AdamW crashes, because the `is_paged` mark survives saving but the memory does not; after copying the state back, a split run equals an uninterrupted one exactly (2×T4). | bitsandbytes'ın sayfalı AdamW'siyle eğitim sürdürülürken çöküyor: `is_paged` etiketi kayıttan sağ çıkıyor, bellek türü çıkmıyor. Durum geri kopyalanınca bölünmüş eğitim kesintisiz olanla birebir aynı (2×T4). | 022, tests/test_paged_state.py | ✅ one resume point tested |
| F18 | Comparing a merged model with its adapter in bf16 arithmetic shows false differences (top token 89 %, KL 0.019) although the merge is exact in float32; a prediction check alone also misses an update applied at 90 % strength. | Birleştirilmiş modeli adaptörüyle bf16 hesabında karşılaştırmak sahte farklar gösteriyor (en olası token %89, KL 0,019); float32'de birleştirme birebir doğru. Yalnızca tahmine bakan denetim, %90 güçte uygulanan güncellemeyi de kaçırıyor. | 022, scripts/export_merged.py | ✅ CPU; 90 % case on a tiny model |
| F19 | v0.1 writes 43/50 complete Turkish tool calls exactly (Mert-Bilge 7, base 2), but asks for a missing value in 1/50 and calls a tool in 15/15 requests that no tool can do. | v0.1 bilgisi tam Türkçe araç çağrılarının 43/50'sini tam doğru yazıyor (Mert-Bilge 7, temel 2), ama eksik değeri 1/50 soruyor ve hiçbir aracın yapamadığı isteklerin 15/15'inde araç çağırıyor. | 023, runs/tooltr | ✅ measured; cause not proven; item review pending |
| F20 | Two tool-calling sources teach opposite behaviour when a value is missing: Marul asks (1,562 conversations), Tool10k always calls at once, with invented values in roughly 60 % of its conversations. | İki araç çağırma kaynağı, değer eksikken birbirinin tersini öğretiyor: Marul soruyor (1.562 sohbet), Tool10k her zaman hemen çağırıyor ve sohbetlerinin kabaca %60'ında değer uyduruyor. | 024, data_filter_v02.json | 🟡 60 % is one reader's estimate; effect on the model not proven |
