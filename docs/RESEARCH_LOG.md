# Research log

A chronological record of every stage, finding and decision in this project. Each entry states the question, the method, the evidence, the decision taken and any open questions. This log is the primary source for the technical report.

| # | Date | Stage | Summary |
|---|---|---|---|
| [001](#001--license-naming-and-landscape-audit) | 2026-12-11 | Planning | License, naming and landscape audit |
| [002](#002--tokenizer-and-special-token-analysis) | 2026-12-11 | Chat template | Tokenizer and special-token analysis → ChatML |
| [003](#003--dataset-and-license-audit) | 2026-12-11 | Data | Audit of 389 HF datasets → provenance rule, v0.1 data mix |
| [004](#004--provenance-investigation-of-the-undisclosed-generator-datasets) | 2026-12-11 | Data | Provenance of Marul, Atlas, cisimcik → Marul likely DeepSeek |
| [005](#005--decision-include-marul-sft-tr) | 2026-12-11 | Data | Marul-SFT-TR included in the main mix (accepted risk) |
| [006](#006--data-pipeline-v01-and-token-budget) | 2026-12-11 | Data | Data pipeline v0.1: 117k clean conversations, 74.7M tokens |
| [007](#007--decontamination-and-pilot-setup) | 2026-12-11 | Data / Training | Decontamination against the official BILGEM eval sets; pilot training setup |
| [008](#008--pilot-attempts-on-kaggle-infrastructure-memory-and-throughput) | 2026-12-11 | Training | First pilot attempts on Kaggle: secrets, transformers v5 API, OOM on a 2-GPU machine → DDP and trained-position logits |
| [009](#009--pilot-run-on-2t4-stable-and-fast-enough-but-generations-degenerate) | 2026-12-11 | Training | Pilot on 2×T4: 380 tok/s, 10 GB, no NaN, eval loss 1.47; generations degenerate and claim to be DeepSeek → diagnosis |
| [010](#010--diagnosis-fp16-is-fine-the-deepseek-identity-is-in-the-base-model-repetition-penalty-suspected) | 2026-12-11 | Diagnosis | fp16 = fp32; Bilge-9B-base itself claims to be DeepSeek; repetition_penalty 1.1 suspected |
| [011](#011--root-cause-repetition-penalty-fixes-for-tool-tokens-and-identity-pilot-2) | 2026-12-11 | Diagnosis / Training | Root cause: generation_config repetition_penalty; trainable tool-token rows; identity set; pilot 2 |
| [012](#012--bilingual-documentation-system-and-model-name-sezgi) | 2026-12-11 | Documentation / Naming | Bilingual (EN/TR) documentation system, experiment registry, report outline; model name *Sezgi* |
| [013](#013--developer-name-abdullah-doğan-and-marul-org-contexts) | 2026-12-11 | Data / Naming | Developer = Abdullah Doğan; Marul company/product contexts dropped (1,817 rows), org phrasings rewritten |
| [014](#014--pilot-2-tool-tags-identity-and-stopping-fixed) | 2026-12-12 | Training / Evaluation | Pilot 2: `<tool_call>` top-1 25 % → 92 %, identity correct, 6/6 samples stop; a voice bug in one identity template fixed |
| [015](#015--pool-rebuilt-for-sezgi-d04-v01-planned-as-one-time-budgeted-session) | 2026-12-12 | Data / Training | Pool rebuilt for Sezgi (110,650 train); v0.1 = one 640-step session (≈12M tokens) with a 10.25 h time budget |
| [016](#016--v01-results-no-duplicates-to-remove-other-bilge-9b-chat-models-exist) | 2026-12-12 | Training / Data / Related work | v0.1: 11.9M tokens, eval loss 1.3654, loss 18 % below base; no near-duplicates in Marul; other Bilge-9B chat models exist, so no "first" claim |
| [017](#017--evaluation-harness-for-base-sezgi-and-other-bilge-9b-models) | 2026-12-12 | Evaluation | Resumable harness: 4 Turkish benchmarks + tool calls, same settings for every model; Colab smoke run prepared |
| [018](#018--colab-smoke-run-the-setup-works-tool10k-references-contain-invented-arguments) | 2026-12-12 | Evaluation / Data | Colab setup works for all three models; Tool10k references contain arguments the user never gave (74 % of conversations, upper bound) |
| [019](#019--an-independent-turkish-tool-calling-test-with-paired-incomplete-requests) | 2026-12-12 | Evaluation | Own Turkish tool-calling test: 160 items, 50 complete/incomplete request pairs, no tool name or request shared with the training pool; not run yet |
| [020](#020--v02-preparation-continuing-a-run-across-sessions-exact-token-count-a-quality-neutral-speed-up) | 2026-12-12 | Training | Split and uninterrupted training give identical weights on CPU; the full pool is 70.5M tokens (≈61 h at v0.1 speed); GPU check and speed benchmark pending |
| [021](#021--main-benchmark-run-sezgi-v01-the-base-model-and-mert-bilge) | 2026-12-12 | Evaluation | 4,964 items × 3 models: Sezgi v0.1 above the base model in our setup, level with Mert-Bilge on three tests, 8 points behind on HellaSwag; part of the gain over the base is format and stopping |
| [022](#022--two-errors-caught-before-v02-and-the-release-resuming-crashed-and-the-merge-check-measured-the-wrong-thing) | 2026-12-12 | Training / Release | Resuming crashed on GPU (paged optimizer state); fixed, split and uninterrupted runs now identical on 2×T4. Merge check moved to float32: the merge is exact; first GGUF built |
| [023](#023--turkish-tool-calling-test-sezgi-v01-calls-tools-well-but-cannot-refrain-from-calling) | 2026-12-12 | Evaluation | Own tool test, 160 items × 3 models: Sezgi v0.1 writes 43/50 complete calls exactly (Mert-Bilge 7, base 2), but asks for a missing value in only 1/50; all models fail the pair metric |
| [024](#024--tool-data-for-v02-tool10k-teaches-inventing-so-only-its-verifiable-part-stays) | 2026-12-12 | Data | Tool10k never asks and invents values in roughly 60 % of its conversations (estimate); v0.2 keeps only its verifiable part: 3,960 → 1,049, pool 107,739 |
| [025](#025--the-authors-chat-trial-of-v01-fluent-but-thin-weak-at-multi-step-arithmetic-and-poor-at-taking-corrections) | 2026-12-12 | Evaluation | 23 chat questions from the author: 6 good, 10 partly, 7 bad; repetition is not in the data; only 537 of 10,448 available maths conversations were in the pool |
| [026](#026--v02-data-checked-maths-and-verifiable-instructions-added-a-gsm8k-translation-rejected-for-its-unknown-translator) | 2026-12-12 | Data | 4,133 maths and 2,925 verifiable-instruction rows added: 114,797 conversations, 71.4M tokens; GSM8K translation rejected (unknown translator) |
| [027](#027--v02-training-plan-one-run-over-several-sessions-that-measures-its-own-speed-first) | 2026-12-12 | Training | Prepared, not started: session 1 measures the speed and fixes the run size; about 75 % of the pool without a speed-up, all of it from about 1.34x; small sets are always kept in full |
| [028](#028--training-moves-to-a-colab-a100-speed-measured-and-our-own-gsm8k-translation-tried) | 2026-12-12 | Training, data | A100 80 GB: 2,653 tokens/s with unquantized weights, about 7.5 h and 98 compute units for the whole pool; Gemma 4 26B chosen for our own GSM8K translation (trial 38 of 40 accepted) |
| [029](#029--our-gsm8k-translation-filtered-and-a-colab-run-that-survives-a-lost-session) | 2026-12-13 | Data, training | 6,803 of 7,473 translated GSM8K training items pass all filters (+1.3 % tokens) and were approved for v0.2; Colab training driver tested: a crashed and a lost session give exactly the weights of an uninterrupted run |
| [030](#030--our-own-turkish-skill-test-300-questions-fixed-before-v02-exists) | 2026-12-13 | Evaluation | 300 new questions in ten groups and the author's own 29; 45 answers computed by program; no question occurs in the training data; one of the author's puzzles has two solutions |
| [031](#031--lora-rank-chosen-r64-is-better-than-r16-at-every-point-and-costs-almost-nothing) | 2026-12-13 | Training | r=64 against r=16 on the same data: validation loss 1.4211 against 1.4463, lower at all 40 training points, same speed; chosen for v0.2; resuming confirmed to keep the optimizer state |
| [032](#032--last-check-before-the-main-run-the-exact-command-killed-and-resumed-and-three-safeguards) | 2026-12-13 | Training | All 121,600 rows checked; the main command, killed and resumed with a small model, gives identical weights; milestone checkpoints, a stop for broken runs and repeated Drive copies added; main run approved |
| [033](#033--one-training-setting-for-40-gb-and-larger-cards-and-a-full-report-after-the-run) | 2026-12-13 | Training, evaluation | The main run may also use a 40 GB A100, still unquantized; after training the job measures the model and writes every curve and matrix |
| [034](#034--v02-is-trained-tool-calling-much-better-science-slightly-better-maths-unchanged-and-a-bias-towards-option-a) | 2026-12-14 | Training, evaluation | v0.2 trained in 8.6 hours, validation loss 1.193; tool test 69.4 % (v0.1: 48.1 %), ARC +3 points, maths unchanged, HellaSwag behind Mert-Bilge with a bias towards option A; it still invents missing values in most incomplete requests |
| [035](#035--skill-test-automatic-part-v02-is-level-with-v01-and-behind-mert-bilge-the-a100-results-hold-on-a-t4) | 2026-12-14 | Evaluation | All checks passed in 98 of 159 skill-test questions (v0.1: 99, Mert-Bilge: 112); the benchmark results of the A100 repeat on a T4; blind scoring page for the author |
| [036](#036--the-authors-blind-scores-no-measurable-difference-between-v01-v02-and-mert-bilge-on-16-open-questions) | 2026-12-14 | Evaluation | 48 answers scored without model names: v0.1 21, v0.2 19, Mert-Bilge 23 of 32 points, no significant difference; the proven gain of v0.2 is tool calling |
| [037](#037--the-new-mert-bilge-kıvılcım-is-ahead-of-v02-on-arc-and-hellaswag-v02-is-ahead-on-tools-part-of-the-gap-is-answer-form) | 2026-12-14 | Evaluation, data inspection | Kıvılcım (new Mert-Bilge) against v0.2: ARC 69.4 to 63.1 and HellaSwag 68.3 to 58.0, tools 43.8 to 69.4, no significant difference on PIQA, GSM8K and the skill test; much of the ARC gap lies in items where v0.2 does not want to answer with a letter |
| [038](#038--prompt-pool-for-the-preference-training-5000-prompts-whose-answers-a-program-can-check) | 2026-12-14 | Data | 5,000 prompts in nine groups whose answers a program can check; benchmark and test questions excluded; nothing generated or trained yet |
| [039](#039--v03-preference-training-on-its-own-answers-two-rounds-broke-tool-calling-a-balanced-third-round-passes-the-release-criteria) | 2026-12-15 | Data, training, evaluation | Preference training (DPO) on v0.2's own checked answers. The first round stopped tool calls, the second invented missing values; a balanced third round meets the rule. v0.3 against v0.2: ARC 69.3 (+6.2), HellaSwag 60.5 (+2.4), PIQA 73.2 (+3.7), GSM8K 61.5 (−3.2, n.s.), tools 67.5 (−1.9, n.s.), skill test 99; every answer now starts with a letter; the tool gains did not carry over to the independent tool test |
| [040](#040--the-turkish-tool-test-prepared-for-publication-a-stand-alone-scorer-that-agrees-on-640-of-640-decisions) | 2026-12-16 | Evaluation | The tool test of log 019 packaged as a dataset (CC BY 4.0) in the standard chat form; a stand-alone scorer agrees with ours on every stored answer of four models, and Sezgi's template renders the standard form to exactly the prompts of the runs; publication waits for the author's review |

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

---

## 003 · Dataset and license audit
**Date:** 2026-12-11 · **Stage:** Data

**Question.** Which Turkish instruction, chat and tool-calling datasets can legally and cleanly go into a model released under the Bilge license?

**Method.**
1. [`scripts/scan_hf_datasets.py`](../scripts/scan_hf_datasets.py) ran 15 Hub searches (language `tr` × instruct, chat, alpaca, sft, function, tool, plus English function-calling queries). It kept every dataset with at least 20 downloads (**389 datasets**), recorded the license tag, and regex-flagged each card for closed-model, open-model, translation and synthetic-data mentions. Output: [dataset_scan_2026-12-11.csv](dataset_scan_2026-12-11.csv).
2. 263 datasets were tagged Turkish. Most were pretraining, speech or MT corpora. I shortlisted **31** instruction, chat or tool-calling candidates and **read each card manually** to find the actual generator or translator model, and the sources of any translated data.
3. I counted Turkish rows (datasets-server API; `aya_dataset` and `oasst2` loaded locally).
4. Web checks covered Gemma 4 licensing, the Llama 3.1 output clause and the existence of a Turkish BFCL.

**Findings.**
1. **The license tag is not enough.** Many Apache-2.0 or MIT datasets were written by closed models, or translated from GPT-generated sources. Example: InstrucTurca (CC-BY-SA) was translated by Arctic (Apache-2.0), but its sources include OpenOrca and tiny-codes, which are GPT outputs.
2. **Llama 3.1+ outputs are incompatible with Bilge naming.** The Llama license requires derived model names to *start with* "Llama". Bilge requires them to start with the author's name. Llama-generated sets (smoltalk, everyday-conversations, and others) are excluded.
3. **Gemma 4 is Apache-2.0** (March 2026), unlike Gemma 1–3. Gemma-4-generated data is clean; Bilge-27B (Gemma 3) remains excluded.
4. **Undisclosed generators are common.** Several high-quality Turkish sets (Marul-SFT-TR, Turkce-Atlas-Instruct, turkish-chat-max-25k) do not name the model that wrote them.
5. **Clean Turkish sources found:**
   - EuroMultiSynth-Instruct `tr`: **236,352** rows, written natively in Turkish by Gemma-4-31B and judge-scored by Qwen3.6-27B. Apache-2.0.
   - aya_dataset Turkish: **4,046** human-written rows. Apache-2.0.
   - atasoglu/turkish-tool-calling-10k: **10,875** rows, fully generated by Qwen3-235B-A22B-2507. MIT.
6. **Clean English tool-calling source for translation:** Toucan-1.5M (Apache-2.0), with trajectories from Qwen3-32B and Kimi-K2 on 495 real MCP servers.
7. **No Turkish tool-calling benchmark exists.** Neither the Hub nor the web search found one. The closest precedent is a machine-translated Thai BFCL (OpenJAI, arXiv 2510.06847). One independent author measured a Turkish xLAM-derived set and published honest limitations, which is useful prior work.
8. Human-written Turkish chat data is scarce: oasst2 has only 37 Turkish messages.

**Decisions.**
- Adopt the **teacher model policy** in [DATA_LICENSES.md](DATA_LICENSES.md). Usable generators: Apache or MIT open models only. Not usable: closed APIs, Llama, Gemma 1–3, undisclosed generators.
- Planned v0.1 data mix, about 20k examples, to be finalized after inspecting samples:

  | Component | Source | Target |
  |---|---|---|
  | General instruction and chat | EuroMultiSynth-Instruct `tr`, highest judge scores, deduplicated and balanced across domains | ~12k |
  | Human Turkish | aya_dataset Turkish (all) | ~4k |
  | Tool calling (TR) | turkish-tool-calling-10k, schema-validated | ~4k |
  | Tool calling (Turkey-specific) | our own synthetic data: e-Devlet, cargo, pharmacy and currency scenarios, Apache teacher | later |

- **Turkish tool-calling benchmark = project contribution.** Translate BFCL's AST categories (to be confirmed: the license of the Gorilla repo), using an Apache or MIT model to translate natural-language fields only. Hand-check a sample and publish it as a separate dataset.
- Contact the Marul-SFT-TR authors about their generator model. If it is clean, the set would add multi-turn and tool-calling depth.

**Open questions.**
- Get the generator models of When2Call and ToolACE from their papers.
- Get the prompt provenance of the barandinho subsets.
- Confirm the license of the BFCL / Gorilla repository.
- Check how EuroMultiSynth's judge scores are distributed in the `tr` config.

---

## 004 · Provenance investigation of the undisclosed-generator datasets
**Date:** 2026-12-11 · **Stage:** Data

**Question.** Three valuable Turkish SFT sets do not name the model that wrote them: Marul-SFT-TR, Turkce-Atlas-Instruct and turkish-chat-max-25k. Can their provenance be established well enough to use them?

**Method.**
1. **Repository forensics:** file lists, commit history, HF discussions, NOTICE files and Turkish READMEs.
2. **Author history:** the model and dataset cards each author has published elsewhere, and how they generated data before.
3. **Data fingerprinting**, over all rows of all three sets:
   - tool-call ID formats, which differ by API (`call_…`, `toolu_…` and so on);
   - non-denial self-identity claims, such as "Ben Claude'um" or "OpenAI tarafından geliştirildim", excluding denial contexts;
   - brand mentions in assistant content and reasoning.
4. **Quality sampling** of random conversations.

**Findings.**

| | Marul-SFT-TR | Turkce-Atlas-Instruct | turkish-chat-max-25k |
|---|---|---|---|
| Rows | 99,847 conversations | 336,146 | 24,543 |
| Card on generation | Detailed recipe pipeline + judge model (score ≥ 8/10, 43% acceptance), but no model named | Written 3 months after upload by a reviewer; "no independent rights review"; recommends legal review | "Third-party LLM services" |
| Author history | Same author's Yedikule-202M-Instruct card says its synthetic set was **"DeepSeek V4 Flash ile üretilmiş"** and documents every source's license | Same author's Turkish-SFT-Dataset-v1.0: **Claude Opus 4.1 10%, Claude Sonnet 4.5 20%**, gpt-oss-120b 30%, Kimi-K2 15% | Author's models are Qwen3.5 fine-tunes; no data-generation disclosure |
| Tool-call IDs | All `null` (stripped) | n/a | n/a |
| Identity leaks (non-denial) | **0** (80 brand mentions, all in denial or identity-training context) | **0** (one false positive: "Kubernetes … Google tarafından geliştirilmiş") | **0** |
| Quality (sample) | Very natural Turkish, multi-turn (86% ≥ 2 user turns), realistic user styles; tool rows also teach *not* calling a tool | Templated "S: … C:" reading-comprehension style | Short-answer tasks (median 26 words) |

**Interpretation.**
- *Marul-SFT-TR* is the most valuable Turkish SFT resource found. It is native Turkish, multi-turn, has 16.7k tool conversations and passed a judge filter.
- The absence of leaks in Marul shows careful generation and cleaning, but it **cannot prove** which model was used: a clean closed-model output would look the same.
- The author's documented use of DeepSeek V4 Flash and their transparent licensing culture make an open-model generator likely, but this is not confirmed.
- *Atlas*: the author has documented using Claude for a sibling dataset, so the risk is high.
- *turkish-chat-max-25k*: the provenance cannot be determined, and the set adds little beyond Marul.

**Decisions.**
- **Marul-SFT-TR:** ask the author (Ahmet Karakuş, Marul AI) for the generator and judge models through an HF discussion on the dataset.
  - If the answer is Apache or MIT models (for example DeepSeek), include it in v0.1 as a major component.
  - Until then, the data pipeline will support it behind a flag (`--include-marul`), so a with/without ablation can be measured.
  - It must not go into a released model without confirmation.
  - Preprocessing if used: replace "Yedikule" and "Marul AI" in system prompts, drop the identity rows, keep the NOTICE attribution, and credit "Marul-SFT-TR by Ahmet Karakuş (Marul AI)" in the model card.
- **Turkce-Atlas-Instruct:** excluded.
- **turkish-chat-max-25k:** excluded (low priority). May ask later.

**Open questions.**
- The Marul author's answer.
- The license of the DeepSeek V4 family, to confirm once the generator is known.

---

## 005 · Decision: include Marul-SFT-TR
**Date:** 2026-12-11 · **Stage:** Data

**Question.** Should Marul-SFT-TR be used before the author confirms its generator model?

**Decision.** Yes. The project owner decided to include it in the main v0.1 mix and accept the residual risk. The reasoning:
- The indirect evidence points to DeepSeek: the same author documents DeepSeek V4 Flash for an earlier synthetic set.
- There are zero non-denial identity leaks in 99,847 conversations.
- The set is Apache-2.0, and its NOTICE attribution requirement is easy to satisfy.
- The value is very high. It is the only large source of native Turkish multi-turn and tool-calling conversations.

**Risk handling.**
- The provenance question is still sent to the author. The answer will be appended here.
- If the author reports a closed-model generator, Marul is removed and the model is retrained without it. The pipeline keeps a switch for this (`--no-marul`).
- The model card states that Marul's generator is undisclosed and names the indirect evidence.
- Preprocessing: rename "Yedikule" and "Marul AI" in system prompts, drop the identity rows, and credit "Marul-SFT-TR by Ahmet Karakuş (Marul AI)".
- A with/without ablation is still run, so Marul's contribution is measured, and a Marul-free fallback model exists.

---

## 006 · Data pipeline v0.1 and token budget
**Date:** 2026-12-11 · **Stage:** Data

**Question.** How do the four sources look in detail? How should they be converted to one training format, and how much data fits in a T4 budget?

**Method.**
- `scripts/download_raw.py` fetches the raw files (~870 MB).
- `scripts/build_sft_data.py` converts, cleans, validates, deduplicates and counts tokens with the Bilge tokenizer. Every drop reason is counted in `docs/data_stats_v0.1.json`.
- The ChatML rendering and the assistant-only label mask live in `bilgetr/chat_format.py`, which the training code also imports. `tests/test_chat_format.py` checks the mask, the tool-call rendering, and that `<|im_start|>` is not doubled. It also checks that tokenizing segment by segment gives the same ids as tokenizing the whole text. All tests pass.

**Findings about the sources.**
- **Marul-SFT-TR:**
  - Every one of the 291k assistant turns carries a `reasoning_content` field (a short Turkish planning trace).
  - 16.7k rows define tools; 12.8k actually call them. The other ~3.9k teach *not* calling a tool, which is useful.
  - Tool calls have no ids, and the tool results are realistic JSON.
- **Identity in Marul:**
  - System prompts name the persona in 13.5k distinct phrasings ("Sen Yedikule'sin, Marul AI'ın ...").
  - 8.9k user turns address the assistant as "Yedikule".
  - 2.3k rows contain assistant identity claims with facts that are false for our model (202M parameters, trained from scratch, 2048 context), plus fake image URLs on `gorsel.marul.ai`.
- **Ambiguous words:**
  - "marul" is also the vegetable: 373 assistant turns use it in recipes.
  - "Yedikule" is also a fortress and district in Istanbul.
  - A naive regex would have corrupted both. The final rules only match the org forms (`Marul AI`, `marulai`, `marul.ai`), and they skip "Yedikule" when it is followed by hisar/zindan/kale/semt/....
- **Turkish morphology constraint:** the replacement persona name must end in a front vowel (e/i). Otherwise the suffixes written after the apostrophe (`'sin`, `'ye`, `'nin`) become wrong. The script enforces this. The placeholders are "Lale" and "Lale Lab"; the final name will be chosen before release.
- **EuroMultiSynth:** all rows are single-turn. 227,907 of 236,352 have judge score 10. Domains are broad (QA, brainstorming, coding, writing, translation, math, ...).
- **turkish-tool-calling-10k:**
  - Each row is a single user turn plus the calls, with no tool result or final answer. The training target is therefore the call itself.
  - 3.5k rows were rejected or scored low by the dataset's own judge.
  - 320 rows have malformed argument JSON, for example an extra `}`.
  - Some accepted rows invent argument values. The first row uses the date "2023-10-04" although the user gave no date. This is a known weakness of the source; tool-calling evaluation must measure argument hallucination.
- **Aya:** 4,046 Turkish rows. Some answers are very short (98 rows under 20 characters).

**Decisions.**
- `reasoning_content` is dropped for v0.1, which will be a non-thinking model. It stays in the raw data for a possible "thinking" variant.
- Marul: drop rows with assistant identity mentions (2,332) and rows whose tool results come from fake Marul services (6). Rename the persona in system and user turns.
- EuroMultiSynth: judge score = 10 only, then a random cap.
- tool10k: judge `accept` with score ≥ 0.9, at most 6 calls, and schema validation (known tool name, argument object, required keys present).
- Validation for all sources: role order, no empty turns, and every tool result must follow a call.
- Exact deduplication on the normalized first user turn, across sources, removed 485 rows.

**Results (`docs/data_stats_v0.1.json`).**

| Source | Raw | Kept | Total tokens | Trained (assistant) tokens | p50 / p95 / max tokens |
|---|---|---|---|---|---|
| Marul-SFT-TR | 99,847 | 97,249 | 64.8M | 35.6M | 622 / 1239 / 1897 |
| EuroMultiSynth (cap 12k) | 236,352 | 12,000 | 6.3M | 4.7M | 509 / 831 / 1146 |
| Aya (tr) | 4,046 | 3,724 | 0.30M | 0.21M | 67 / 199 / 550 |
| tool-calling-10k (cap 4k) | 10,875 | 4,000 | 3.2M | 0.38M | 813 / 1339 / 2355 |
| **Total** | | **116,973** | **74.7M** | **40.9M** | |

- Only one training example is longer than 2048 tokens, so `max_seq_length = 2048` loses almost nothing and saves T4 memory.
- Tool rows are mostly prompt: the system prompt with schemas makes up 88% of the tokens of a tool10k row.

**Token budget (estimate, to be measured in the pilot).**
- QLoRA on a 9B model on one T4 is roughly 400–600 tokens/s, which is about 1.5–2M tokens per hour.
- The full pool (74.7M tokens) would take about 40–50 GPU hours per epoch, more than the weekly Kaggle quota (30 h).
- The v0.1 training mix will therefore subsample Marul, prioritizing its multi-turn and tool rows. Target: about 20–25M tokens (~12–15 h), split over two Kaggle sessions with checkpoint resume. The exact size will be set after the pilot measures real throughput.

**Open questions.**
- Real T4 throughput (pilot).
- Marul subsampling strategy: uniform, or upweight tool and multi-turn rows.
- Decontamination against the evaluation sets (ARC-TR, GSM8K-TR, HellaSwag-TR, PIQA-TR) before training. **This must be done.**

---

## 007 · Decontamination and pilot setup
**Date:** 2026-12-11 · **Stage:** Data / Training

**Question.** Does the training data contain the evaluation benchmarks? What is needed to run a first training on a Kaggle T4?

**Evaluation sets.**
- The Bilge-9B-base card does not name its eval datasets. The BILGEM-AI organization on HF publishes them, so they are used for decontamination now and for evaluation later:
  - [ARC-Challenge-TR](https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR): 1,172 test items, CC-BY-SA-4.0.
  - [GSM8K-TR](https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR): 1,319 test items, MIT.
  - [Hellaswag-TR](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR): 1,554 validation items, native Turkish how-to and Q&A texts.
  - [PIQA-TR](https://huggingface.co/datasets/BILGEM-AI/PIQA-TR): 1,838 validation items plus 150 few-shot items.
- Using the same sets makes our scores directly comparable to the base model card.
- The sets carry canary GUIDs and ask not to be trained on.

**Method (`scripts/decontaminate.py`).**
- Turkish-aware normalization (İ/I handling, punctuation removed).
- Every eval text field (question, choices, solution; both Turkish and English) is indexed:
  - fields with at least 13 words: all their 13-grams;
  - fields with 8 to 12 words: the whole field;
  - shorter fields are skipped as too generic (8,160 ARC and 5,337 PIQA fields).
- A training record is removed if any message contains an indexed n-gram or a canary GUID. An 8-token prefix pre-filter makes a full pass take about 40 seconds.

**Findings.**
- First pass (on the data from log 006): 6 hits.
  - 5 Aya records were **true contamination** with HellaSwag-TR. HellaSwag-TR contexts come from Turkish web Q&A snippets, and the human-written Aya answers copied the same paragraphs, for example the pregnancy weight-gain and canker-sore passages. One Aya answer matched 10 HellaSwag items.
  - 1 Marul record matched an ARC choice ("Aynı hız ve yönde hareket etmeye devam eder."). This is a generic physics sentence and likely a false positive.
- The inspection showed a second identity problem: 3,632 Marul **system prompts** state Yedikule's model facts ("sıfırdan eğitilmiş", "202 milyon parametre", "2048 token"). System turns are not trained, but the model would learn to act under false facts. These rows are now dropped (`system_false_model_facts`). The ARC-matching row was among them.
- Final pass: 5 records removed (Aya ↔ HellaSwag-TR), 23 distinct HellaSwag items involved. No GSM8K, PIQA or canary hits. The details are in `docs/decontamination_v0.1.json`.
- **Limitation:** n-gram matching only finds verbatim overlap. A differently translated GSM8K or ARC item would not be found. A semantic (embedding) check is a possible later addition.

**Final v0.1 pool.** 112,221 train and 1,133 validation conversations, about 72M tokens. Marul: 93,635 rows. The stats are in `docs/data_stats_v0.1.json`.

**Pilot training setup.**
- `scripts/train_sft.py` uses plain transformers, PEFT and bitsandbytes, because Bilge requires transformers ≥ 5 and Unsloth support for that is unverified.
- Settings:
  - 4-bit NF4 with double quantization; fp16 compute (T4 has no bf16); fp32 LoRA weights.
  - LoRA r=16, α=32 on all attention and MLP projections.
  - Gradient checkpointing, paged 8-bit AdamW, cosine learning rate 2e-4, max length 2048.
  - `<tool_call>` rows mean-initialized (variant A).
- Memory estimate: about 3.9 GB for the 4-bit body, 2.4 GB for the fp16 embeddings and lm_head (144k × 4096 each), 0.75 GB for LoRA and its optimizer, plus activations and fp32 logits. Total 10–11 GB of the T4's 15 GB.
- `notebooks/kaggle_pilot.ipynb` clones the repo, rebuilds the data from the raw sources, decontaminates, and trains 120 steps on 2,000 examples. It reports tokens/s, peak memory, eval loss and sample generations (chat, math, a tool call).
- **Risk to watch:** Bilge was trained in bf16. fp16 activations can overflow and produce NaN losses. If that happens, the fallbacks are: keep the norms or lm_head in fp32, or train on a bf16-capable GPU.

**Open questions.** Pilot throughput, which sets the v0.1 data size, and whether fp16 is stable.

---

## 008 · Pilot attempts on Kaggle: infrastructure, memory and throughput
**Date:** 2026-12-11 · **Stage:** Training

**Question.** Does QLoRA SFT of Bilge-9B run on Kaggle T4s, and how fast?

**Infrastructure findings (runs 1–4).**
- The notebook reads code from a private Kaggle dataset (`bilge-9b-instruct-tr-code`), a snapshot of this repo with its commit id in `CODE_VERSION`. `scripts/kaggle_sync_code.sh` uploads it.
- **Kaggle secrets are dropped when a notebook version is pushed with the CLI** (`kaggle kernels push`). `HF_TOKEN` then fails with `HTTP 400` and the run stops. Runs 1, 2 and 4 failed this way. Rule adopted: the notebook is never pushed from the CLI again. Code changes go only to the dataset, and runs are started from the Kaggle UI with *Save Version → Save & Run All*.
- transformers 5.x removed `warmup_ratio` and `group_by_length` from `TrainingArguments` (run 3). They are replaced by `warmup_steps=0.03` (a float below 1 is a ratio) and `train_sampling_strategy="group_by_length"`. Before the next GPU run, the whole training loop was checked on CPU with a tiny random Qwen3 model: train, eval, save, resume and generate.

**Run 5 (first real training).**
- The data rebuild on Kaggle reproduced the local pool exactly: 112,221 train and 1,133 val rows, with the same 5 Aya ↔ HellaSwag-TR removals. Pilot subset: 2,000 examples, 640 tokens on average.
- Loss at steps 5–30: 3.37, 3.60, 3.72, 2.92, 3.17, 3.42. Gradient norms were 0.24–1.1. **No NaN or overflow in fp16** over 30 steps.
- **Out of memory at step 30.** The run tried to allocate 1.9 GiB with 13.9 GB already in use.
  - Cause: the Kaggle "T4 x2" machine has two GPUs, and the script ran as one process with `device_map={"": 0}`. Trainer then sets the micro-batch to `per_device_batch × n_gpu = 2` but keeps everything on GPU 0. Two padded sequences produce fp32 logits over the 144k vocabulary, and with their gradient that came to more than 1.9 GiB.
- **Throughput.** About 80 s per optimizer step of 32 examples, about 20k tokens, so **≈ 250 tokens/s on one T4**. The logged `tokens_per_sec_est` (≈ 127) assumed 16 examples per step and was wrong by a factor of 2.
- Steps took 43–130 s because `group_by_length` puts similar lengths together.

**Changes (commit eb2650a).**
1. **DDP on all visible GPUs.** Started with plain `python` on a multi-GPU machine, `train_sft.py` downloads the model once and relaunches itself under `torchrun`. Each process holds its own 4-bit copy of the model; DDP syncs the LoRA gradients. Expected speed is about 2× (≈ 500 tokens/s). The Kaggle notebook did not need to change.
2. **Logits only at trained positions.** A custom `compute_loss` passes the positions whose shifted label is not -100 as a `logits_to_keep` index tensor. The call still goes through the DDP wrapper. Loss normalization copies Trainer's: the sum is divided by the global number of target tokens, then multiplied by the number of processes.
   - Prompt and system tokens no longer get a 144k-wide fp32 logit row, which removes most of the logit memory.
   - On CPU the training step was also 2.6× faster.
3. **Real throughput** comes from Trainer's `num_input_tokens_seen` (non-padding tokens, all processes).

**Verification (CPU, tiny random Qwen3, real tokenizer and data).**
- The new loss equals the model's own loss on the same batch (11.903725 vs 11.903725).
- Four optimizer steps with gradient accumulation give **identical loss curves** for stock Trainer and the new trainer.
- A 2-process DDP run (torchrun, gloo, in WSL Ubuntu) gives **the same loss curve** as one process with 2 examples per micro-batch. Gradient normalization across processes and accumulation steps is therefore correct.

**Next.** Re-run the pilot on 2×T4 and measure tokens/s, peak memory per GPU, fp16 stability over 120 steps, eval loss and sample generations.

---

## 009 · Pilot run on 2×T4: stable and fast enough, but generations degenerate
**Date:** 2026-12-11 · **Stage:** Training

**Run.** Kaggle "T4 x2", code `eb2650a`, DDP with 2 processes. 2,000 examples, 120 optimizer steps of 32 examples (≈ 1.9 epochs of the subset), LoRA r=16, lr 2e-4, cosine schedule. The full summary is in `docs/runs/pilot_summary.json`.

**Systems result: success.**
| | |
|---|---|
| Throughput | **380 tokens/s** (2.50M non-padding tokens in 1.83 h) → **7.3 h per 10M tokens** |
| Peak GPU memory | **9.96 GB** per GPU (OOM-free; ~5 GB headroom) |
| fp16 stability | no NaN/inf in 120 steps; grad norm 0.12–0.32 |
| Train loss (assistant tokens) | 1.66 (step 5) → ~1.40 (step 115–120) |
| Eval loss (200 val conversations) | 1.478 (step 60) → **1.465** (step 120), ppl ≈ 4.3 |

Throughput is 1.5× the single-T4 run of log 008 rather than 2×. The two processes wait for each other at every step, and group-by-length leaves the two ranks with batches of different lengths.

At 380 tokens/s:
- the full 72M-token pool needs ≈ 53 h per epoch, about 1.8 weeks of Kaggle quota;
- a 20M-token v0.1 subset needs ≈ 15 h, i.e. two 12 h sessions with resume.

**Quality result: not usable yet.** The four greedy samples (`docs/runs/pilot_summary.json → samples`) show three problems.
1. **The model does not stop.** None of the samples ended with `<|im_end|>`. Each one ran for all 256 new tokens and drifted into emoji, unbalanced quotes and markup.
2. **Coherence breaks down quickly.** The math answer misreads 3/8 as 2/5 and turns into LaTeX garbage. The tool prompt produces a mangled, escaped JSON (`kargo_taktik`, `takimo/no`) with no `<tool_call>` token.
3. **Wrong identity.** The model answers "Ben DeepSeek, … 2024 Temmuz itibarıyla güncel bilgilere sahibim … dosya yükleme özelliğim var … Ücretsizim". This is DeepSeek-V3's own self-description.
   - The string "DeepSeek" does **not** occur anywhere in the training pool (0 hits). Only 41 of 112k first user turns ask who the model is.
   - So the identity does not come from our SFT data. It comes either from Bilge-9B-base's pretraining data or from the DeepSeek-generated style of Marul (log 004) evoking DeepSeek's persona. The base-model generations in the diagnosis below will separate the two.

**Why the loss and the samples disagree.** An eval loss of 1.47 on assistant tokens should give at least locally fluent greedy text. Possible causes:
- **(a) fp16 numerics.** Bilge was trained in bf16, and residual-stream activations above 65,504 overflow in fp16. Training under autocast may survive this while generation degrades.
- **(b) Under-training.** Only 2.5M tokens were seen. End-of-turn and tool-call tokens are rare, and the `<tool_call>` rows in lm_head are frozen at the mean embedding.
- **(c) A train/inference mismatch** in generation.

**Diagnosis set up** (`scripts/diagnose_precision.py`, notebook `notebooks/kaggle_diag`). The pilot adapter and the base model are run on the same 64 val conversations and the same 6 prompts, under fp16 (GPU 0) and fp32 (GPU 1) in parallel, then under bf16 (emulated on the T4). Recorded for each run:
- eval loss;
- mean log-probability and top-1 rate of `<|im_end|>` at the true end of the answer;
- the largest activation and the inf/nan count per decoder layer;
- greedy samples, with whether each one stopped.

How to read the outcomes:
- fp32 coherent but fp16 not → precision is the cause. Fixes: fp32 in the critical modules, or a bf16-capable GPU.
- Both degenerate → under-training or a format problem.
- The base model already says "DeepSeek" → the identity comes from pretraining, and an identity SFT set is needed either way.

**Infrastructure.** Only the model is gated; every training and eval dataset is public. A one-time notebook `bilge-9b-mirror` copies Bilge-9B-base into its own Kaggle output with the HF token. Later notebooks mount that output with `kernel_sources`. They need no secrets, so they can be pushed from the CLI.

---

## 010 · Diagnosis: fp16 is fine, the DeepSeek identity is in the base model, repetition penalty suspected
**Date:** 2026-12-11 · **Stage:** Diagnosis

**Run 1.** `notebooks/kaggle_diag` ran `scripts/diagnose_precision.py` on the pilot adapter: 64 val conversations, 6 prompts, 200 greedy tokens each. The raw results are in `docs/runs/diag1/{fp16,fp32,bf16}.json`.

| precision | variant | eval loss | p(`<|im_end|>`) at answer end, mean log-prob / top-1 | peak activation (layer) | inf/nan | samples that stopped |
|---|---|---|---|---|---|---|
| fp16 | adapter | 1.3234 | −0.389 / 94.4 % | 32,416 (35) | 0 | 0 / 6 |
| fp32 | adapter | 1.3232 | −0.389 / 93.3 % | 32,401 (35) | 0 | 0 / 6 |
| bf16 (emulated, 32 conv.) | adapter | 1.4598* | −0.404 / 96.5 % | 32,512 (35) | 0 | 0 / 6 |
| fp16 | base | 1.5298 | −2.777 / 45.5 % | 32,512 (35) | 0 | 0 / 6 |
| fp32 | base | 1.5291 | −2.777 / 44.9 % | 32,480 (35) | 0 | 0 / 6 |

\*bf16 ran on a different 32-conversation subset, so its loss is not comparable.

**Findings.**
1. **fp16 is not the problem.** fp16 and fp32 agree to the 4th decimal on loss and give the same greedy text. The largest activation (≈ 32.4k, at the last layer) is half of the fp16 maximum (65,504). This margin is enough, but it should be watched after longer training. T4 fp16 training is therefore valid.
2. **The SFT works under teacher forcing.** The adapter lowers loss from 1.53 to 1.32 on the same tokens. The probability of `<|im_end|>` at the true end of an answer rises from 6 % (log-prob −2.78) to 68 % (−0.39), and its top-1 rate from 45 % to 94 %.
3. **Yet no greedy sample stopped, in any setting.** Teacher forcing says the model wants to end, while free generation never does. That points to the generation setup rather than the weights. Bilge's `generation_config.json` sets `repetition_penalty: 1.1` (with `do_sample: true, temperature: 0.6, top_p: 0.9`), and `generate()` applies the penalty even when `do_sample=False`.
   - `<|im_end|>` already occurs in every prompt, after the user turn, so its logit is penalized.
   - Every token the answer has used becomes less likely. This pushes greedy decoding towards rare tokens, which fits the stray `\(^{1}\)` and LaTeX junk.
   - Run 2 tests this directly: penalty 1.0 against 1.1.
4. **The DeepSeek identity comes from Bilge-9B-base itself.** Without the adapter, the base model answers "Ben DeepSeek, … **深度求索** (Deep Seek) tarafından geliştirildim … **2024年7月27日** itibarıyla güncel bilgilere sahibim … dosya yükleme özelliği". This is DeepSeek's own self-description, partly in Chinese.
5. **The base model emits reasoning traces in ChatML.** Given a ChatML prompt, the base model often starts with a third-person plan: "Kullanıcı … istiyor. … Cevap verirken … dikkat etmeliyim". This is the style of DeepSeek-R1 traces without `<think>` tags. Together with finding 4, this indicates that **Bilge-9B-base's pretraining or mid-training data contains DeepSeek-generated chat and reasoning transcripts in ChatML**. It also explains why the base model already gives `<|im_end|>` top-1 45 % at answer ends.
   - Consequence: an **identity SFT set** (name, developer, "Built with Bilge" / based on Bilge-9B by TÜBİTAK BİLGEM) is required in any case. Our data has only 41 identity-style prompts, so the base prior wins.
   - This is a notable property of the base model to document in the model card and the report.
6. **Infrastructure: loading through `kernel_sources` is slow.** Loading the 18 GB safetensors from the mounted mirror output took **2,430 s** per process, about 7.5 MB/s. Two processes read concurrently, and safetensors reads through mmap with random access. Downloading from the HF Hub took about 1 minute. Run 2 times a sequential copy to local disk first.

---

## 011 · Root cause: repetition penalty. Fixes for tool tokens and identity; pilot 2
**Date:** 2026-12-11 · **Stage:** Diagnosis / Training

**Diagnosis run 2** (`docs/runs/diag2/`). Same pilot adapter, fp16, 300 greedy tokens, `repetition_penalty` set explicitly. GPU 0 used 1.0, GPU 1 used 1.1 (Bilge's default).

| | penalty 1.1 | penalty 1.0 |
|---|---|---|
| adapter: samples that stopped | 0 / 6 | **5 / 6** (104, 53, 81, 15 and 3 tokens) |
| base: samples that stopped | 0 / 6 | 3 / 6 |

With penalty 1.0 the adapter's answers are correct and well formed:
- **math:** "32 × 3 = 96, 96 ÷ 8 = 12 … 32 − 12 = 20 erkek öğrenci";
- **checklist:** a clean 5-item list;
- **river question:** "Kızılırmak" and stop.

**Conclusion.** The degenerate samples of logs 009 and 010 were caused by Bilge's `generation_config.json`, whose `repetition_penalty: 1.1` `generate()` applies to greedy decoding too. The fine-tuned weights were fine. All our generation code now sets `repetition_penalty=1.0, temperature=None, top_p=None` explicitly. **The model card must tell users to override this default.**

**Remaining problems in the penalty 1.0 samples.**
1. **Tool call.** The adapter writes the exact JSON `{"name": "kargo_takip", "arguments": {"takip_no": "123456789"}}`, but without `<tool_call>` / `</tool_call>`, and then loops (`.\(^{n}\)`). The two tag rows of embed_tokens and lm_head were mean-initialized but **frozen**. LoRA does not reach them, so their logit is never trained to win.
2. **Identity.** Both the adapter and the base model give a detailed DeepSeek self-description: "128K bağlam uzunluğu … dosya yükleme (resim, txt, pdf, ppt, word, excel) … Ücretsiz … web arama (manuel olarak etkinleştirilmesi gerekiyor)". This is DeepSeek's product description, so it was memorized during Bilge's pretraining.
3. **The base model leaks the chat format.** After an answer it continues with `user` / `assistant` turns of its own, or with tags like `</1user>`. This confirms ChatML-like dialogue data in its pretraining (log 010).

**Fixes (code).**
- **Trainable tool-token rows** (`bilgetr/tool_tokens.py`). Thin wrappers replace the embedding rows and the lm_head logits of ids 6 and 7 with two trainable fp32 parameters of 2 × 4096 each, initialized to the mean row. They cost a few KB.
  - PEFT's `trainable_token_indices` was rejected: it rebuilds the full 144k × 4096 matrix on every forward, and its dense gradients would add about 4.7 GB on a T4.
  - The rows are always in the graph, so DDP with `find_unused_parameters=False` keeps working.
  - They are saved as `tool_tokens.safetensors` with the adapter and in every checkpoint (callback), restored on `--resume`, and merged by row assignment for export.
  - Tests (`tests/test_tool_tokens.py`, 5 tests): non-tool logits unchanged; tool logits = hidden · row; gradients flow; a tiny model learns to emit `<tool_call>` (p > 0.5); save/load/merge round-trip.
  - Also tested end to end: 2-process DDP plus checkpoint and resume in WSL.
- **Identity set** (`bilgetr/identity.py`): 226 conversations written from templates, so there is no licence question and no model-generated text. 194 are Turkish and 32 English, covering 14 intents:
  - who it is and who developed it; the base model; not DeepSeek/ChatGPT/…;
  - no internet unless a tool is given; text only; knowledge cutoff; not a person; can make mistakes; languages; tool use.
  - They say it was fine-tuned by the developer from TÜBİTAK BİLGEM's open Bilge-9B ("Built with Bilge"), and explicitly not made by TÜBİTAK BİLGEM.
  - Name and developer are parameters (placeholders *Lale* / *Lale Lab* until the final name is chosen).
  - `build_sft_data.py` includes the set by default (`--no-identity` to drop it), and `train_sft.py --keep-sources identity` keeps it in full when sampling.
- New pool after the rebuild and decontamination: **112,445 train / 1,135 val** (identity 224 / 2; the same 5 Aya ↔ HellaSwag removals).

**Infrastructure.**
- A sequential copy of the mounted mirror to local disk takes **131 s**, and the model then loads in **78 s**. Loading through the mount took 2,430 s.
- `scripts/kaggle_job.py` writes reproducible job notebooks: mirror mount, local copy, `%%bash` steps. It pushes them from the CLI with no secrets and no clicks.

**Pilot 2 (running).** Same budget as pilot 1 (2,000 examples + 224 identity, 120 steps, 2×T4), with the trainable tool rows and penalty 1.0. Afterwards come a general diagnosis (64 val conversations) and a tool diagnosis (40 tool10k val conversations, which measures p(`<tool_call>`) at call starts).

---

## 012 · Bilingual documentation system and model name: Sezgi
**Date:** 2026-12-11 · **Stage:** Documentation / Naming

**Question.** How should the project be recorded so that, at the end, any output (model card, technical report, paper, Turkish report) can be written from the records alone? What is the model called?

**Decision 1: documentation system** ([docs/README.md](README.md)).
- This log stays the canonical record. A full Turkish edition with the same entry numbers and dates is kept in [tr/ARASTIRMA_GUNLUGU.md](tr/ARASTIRMA_GUNLUGU.md); entries 001–011 were translated. Both are updated in the same commit from now on.
- [experiments.csv](experiments.csv) registers every run (data builds, trainings, diagnoses, evaluations) with date, status, log entry, commit, platform, configuration, data, key metrics and artifact paths. Runs 1–4 have no recorded commit and are left blank rather than guessed.
- [report/OUTLINE.md](report/OUTLINE.md) is the skeleton of the technical report and paper. It maps each section to log entries, lists planned tables and figures, and keeps a **findings ledger** (F01–F11): each citable claim, in both languages, with its evidence and status.
- [GLOSSARY.md](GLOSSARY.md) fixes the English–Turkish term pairs so the two editions stay consistent.
- `scripts/check_docs.py`, also run by the test suite (`tests/test_docs.py`), checks that both logs have the same entries and dates, that each index link matches its heading anchor, and that every registry row points to an existing entry and existing artifacts. Its first run found a broken index link to entry 010 in this log, which was fixed.

**Decision 2: name.** The project owner chose **Sezgi** ("intuition").
- It pairs with the base model's name (*bilge* = wise) without reusing it, so the assistant is not mistaken for an official BİLGEM release.
- It ends in *i*, so the Turkish suffixes in the identity templates and the Marul persona replacement ('yim, 'yi, 'ye, 'nin) are correct without change.
- No Hugging Face model or dataset with this name was found (Hub search, 2026-12-11), and a web search found no LLM product of that name. A trademark search (TÜRKPATENT) has not been done.
- Release name, following the Bilge naming policy (log 001: own name or brand first, "Bilge" second): **`Sezgi-Bilge-9B-Instruct-TR`**.
- `build_sft_data.py` now defaults to `--assistant-name Sezgi`. Pilot 2 still trains with the placeholder *Lale*; the name only enters the data at the next rebuild.

**Open questions.**
- The developer name used in the identity set ("… tarafından geliştirildim") and as the Marul `org-name` replacement. The placeholder *Lale Lab* remains until the owner decides.

---

## 013 · Developer name: Abdullah Doğan, and Marul org contexts
**Date:** 2026-12-11 · **Stage:** Data / Naming

**Decision.** The project owner, who has no company, chose their own name as the developer: the identity set says Sezgi was developed by **Abdullah Doğan** from TÜBİTAK BİLGEM's Bilge-9B, and the Marul persona replacement uses the same name for "Marul AI". Both are now the defaults of `build_sft_data.py` (`--developer`, `--org-name`).

**Problem.** "Marul AI" appears in Marul's system and user turns about 50k times. A person's name reads correctly in most of these ("… tarafından geliştirildin", "…'ın Türkçe yapay zeka asistanı", "… geliştirdi."), but some contexts describe a company with products: "Marul AI'ın web sitesinde ve mobil uygulamasında hizmet veren …" (1,018), "Marul AI uygulamasını telefondan kullanıyor" / Android app (729), `marulai.com.tr` and Play Store (195), "Marul AI'ı kim kurdu" / founder (83). With a person's name these would teach false facts (an app or web site under the developer's name), and two phrasings only fit an organization: "Marul AI'da geliştirildin" (1,044) and "Marul AI ekibi seni …" (1,075).

**Method.**
- New drop rule `org_product_context`: any Marul row whose system or user turn mentions Marul AI's web site, mobile or Android app, `marulai.com`, Play Store or its founder is removed.
- Rewrites before the generic replacement: "Marul AI'da geliştiril…" → "{developer} tarafından geliştiril…", "Marul AI ekibi seni" → "{developer} seni".
- The replaced contexts were then listed and read: every frequent form is grammatical ("Abdullah Doğan tarafından geliştirildin", "Abdullah Doğan'ın Türkçe yapay zeka asistanı", "Abdullah Doğan seni Türkçe konuşan insanlara …", "Abdullah Doğan geliştirdi.").

**Result.** Marul before decontamination: 99,847 raw → **92,060 kept** (assistant identity 2,332; false model facts in system prompt 3,632; **org product context 1,817**; fake Marul tool results 6). The full pool is rebuilt with these rules, the name Sezgi and the new developer before the v0.1 run; the rebuild will be registered in experiments.csv.

**Note.** The developer's real name will appear in the model's answers and in the model card. This is the owner's explicit choice.

---

## 014 · Pilot 2: tool tags, identity and stopping fixed
**Date:** 2026-12-12 · **Stage:** Training / Evaluation

**Run (P02).** Kaggle "T4 x2", code `f549b36`, DDP with 2 processes, started from the CLI job generator (no secrets). Same budget as pilot 1: 2,000 sampled examples plus all 224 identity conversations (2,224), 120 optimizer steps of 32, LoRA r=16, lr 2e-4. New: trainable `<tool_call>`/`</tool_call>` rows (log 011), identity set (placeholder name *Lale*, developer *Lale Lab*), generation with `repetition_penalty=1.0`. Then two diagnoses on the trained adapter: general (64 val conversations, adapter and base) and tools (40 tool10k val conversations). Raw outputs: `docs/runs/pilot2/`.

**Systems.**
| | Pilot 1 (P01) | Pilot 2 (P02) |
|---|---|---|
| Throughput | 380 tok/s | **330 tok/s** (8.4 h per 10M tokens) |
| Peak GPU memory | 9.96 GB | **10.8 GB** |
| Train loss, last steps | ~1.40 | ~1.37 |
| Eval loss (200 val) | 1.465 | 1.498 |
| fp16 | no NaN/inf | no NaN/inf; peak activation 32,463 (layer 35), same as before |

- The eval loss is not comparable between the pilots: the pool was rebuilt (identity rows added, split changed), and on the 64-conversation diagnosis subset the base model's loss also moved, from 1.53 to 1.77.
- Throughput fell by 13 % and memory rose by 0.8 GB. Likely causes, not yet separated: shorter examples on average (588 vs 640 tokens, the identity conversations are short, so fixed per-step costs weigh more), and the tool-row head wrapper, which writes into a copy of the kept-position logits. At 330 tok/s a 20M-token v0.1 needs ≈ 17 h.

**Teacher-forced metrics** (fp16, penalty 1.0).
| Set | Variant | Loss | `<|im_end|>` top-1 (mean log-prob) | `<tool_call>` top-1 (mean log-prob) at call starts |
|---|---|---|---|---|
| general, 64 val conv. | base | 1.7746 | 39.6 % (−2.648) | 25.0 % (−2.686), n=12 |
| general, 64 val conv. | **adapter** | **1.6066** | **92.9 %** (−0.453) | **91.7 %** (−0.548), n=12 |
| tool10k, 40 val conv. | **adapter** | **0.3763** | **97.5 %** (−0.264) | **92.2 %** (−0.492), n=103 |

**Generations (greedy, penalty 1.0, 6 prompts).** The adapter stops in **6/6** (3–27 new tokens for short answers); the base model stops in 2/6.
- **Tool call:** `<tool_call>{"name": "kargo_takip", "arguments": {"takip_no": "123456789"}}</tool_call><|im_end|>`. This is the exact target format, followed by a clean stop. In pilot 1 the same prompt gave the right JSON without tags and then looped.
- **Identity:** "Merhaba! Ben Lale, Türkçe konuşan bir yapay zeka asistanıyım. … Bilge-9B tabanlı bir modelim; beni Lale Lab geliştirdi." The base model, on the same prompt: "Ben DeepSeek, DeepSeek şirketi tarafından geliştirilmiş …" with its 128K / file upload / web search product description. 226 template conversations were enough to replace the pretrained identity.
- **Math** (20 boys), **checklist** (5 items), **river** ("1.355 km uzunluğundaki Kızılırmak") are correct and stop.
- **Base model on the tool prompt:** it writes the call JSON and `</tool_call>` but no opening tag, then repeats the call and closing tags. This is further sign of tool-call transcripts in its pretraining (log 010), with the untrained `<tool_call>` row (log 002) never winning.

**Problem found: wrong voice in one identity answer.** Asked "Seni kim geliştirdi? Hangi modele dayanıyorsun?", the adapter answered "… Bilge-9B modelini kullandım; üzerine ince ayar yaparak asistan hâline getirdim", speaking as the developer. The cause was our template: one answer said "Bilge-9B modelini **kullandım**". The model copied the first-person verb and extended it. Fixed in `bilgetr/identity.py` ("Temelimde … Bilge-9B modeli var"). A scan of all templates for first-person developer verbs (kullandım, getirdim, eğittim, yaptım) found no other case. An answer suited to a single-person developer was also added ("bağımsız ve açık bir proje olarak … BİLGEM'in resmî bir ürünü değil").

**Conclusion.** All three problems of pilot 1 are solved at pilot scale: degenerate output (penalty), missing tool tags (trainable rows) and DeepSeek identity (identity set). The recipe is ready for the v0.1 run.

**Next.**
- Rebuild the pool with the name *Sezgi*, developer *Abdullah Doğan* (logs 012–013) and the fixed template.
- v0.1: about 20M tokens (≈ 17 h at 330 tok/s) in two Kaggle sessions. The checkpoint of session 1 has to reach session 2: session 2 will mount the output of session 1 as a kernel source and resume.
- Before release: benchmark evaluation (ARC-TR, GSM8K-TR, HellaSwag-TR, PIQA-TR) and a tool-calling evaluation that also counts hallucinated arguments.

## 015 · Pool rebuilt for Sezgi (D04); v0.1 planned as one time-budgeted session
**Date:** 2026-12-12 · **Stage:** Data / Training

**Question.** Is the pool ready for the release name and developer, and how do we fit v0.1 into the Kaggle quota while nobody is at the computer?

**Data (D04).** `build_sft_data.py` with the new defaults (assistant *Sezgi*, developer and org *Abdullah Doğan*, Marul org rules of log 013, fixed identity template of log 014).
| | D03 (pilot 2) | **D04** |
|---|---|---|
| Marul kept | 93,635 | **91,822** (−1,817 company/product contexts) |
| Marul multi-turn / with tools / with a tool call | 80,086 / 16,317 / 12,495 | 78,526 / 16,068 / 12,317 |
| Identity conversations | 226 | 226 (fixed developer answer) |
| Train / val | 112,450 / 1,135 | **110,655 / 1,117** |
| After decontamination | 112,445 | **110,650** (5 Aya rows overlap HellaSwag-TR, as before) |

A name-leak check over `train.jsonl`: *Sezgi* appears in 49,845 rows and *Abdullah Doğan* in 44,169 (mostly rewritten Marul system prompts). The remaining *Marul* hits (177 rows) are the vegetable or fictional businesses such as "Marul Fuar Merkezi"; *DeepSeek* (35 rows) appears only in identity answers that deny any link to DeepSeek; *Lale* is the flower or fictional characters. The two new developer answers are present.

**Error recorded.** The first local decontamination run stopped with `PermissionError [WinError 32]`: on Windows, `train.jsonl` cannot be renamed while another process reads it, and our own leak scan was reading it at the same time. The chain used `;`, so the shell still reported exit 0. A rerun with nothing else reading the file gave the result above. Kaggle (Linux) builds its own copy and is not affected. Lesson: check the decontamination log, not only the exit code.

**Plan change: one session instead of two.** Log 014 planned ≈20M tokens in two sessions (≈17 h), with session 2 mounting session 1's checkpoint. Three facts changed the plan:
- the weekly GPU quota left is 23 h, and the evaluation still needs GPU time;
- nobody will be at the computer to start session 2 when session 1 ends;
- the resume path across sessions is untested, and a failure would waste a full session.

v0.1 is therefore one session: 20,480 sampled examples plus all 226 identity conversations, **640 optimizer steps** (32 sequences per step). At the pilot 2 rate (≈18.8k tokens per step, 53.9 s per step), this is **≈12M tokens in ≈9.6 h** plus about 16 min of evaluation every 80 steps. It is 5.3× the data of pilot 2 and ≈18 % of the pool.

**Safety: a time budget.** Kaggle kills a session at 12 h, and a killed job may lose its adapter. `train_sft.py` gained `--time-budget-hours` (`TimeBudgetCallback`): after the budget, training stops and saves. The stop decision is all-reduced across DDP ranks, because a rank that stops alone would hang the other. v0.1 uses 10.25 h. If throughput is lower than measured, training ends early with a saved adapter and a learning rate that has not fully decayed, and `summary.json` records the step (`stopped_by_time_budget_at_step`). A unit check passed (no stop inside the budget; stop and save after it). The last checkpoint, with optimizer state, is kept so a later run can continue.

**Decision.** Launch V01 as the `sezgi-v01` Kaggle job (`python scripts/kaggle_job.py v01 --push`), followed by the pilot 2 diagnosis on general and tool-call val data.

**Open questions.**
- Is ≈12M tokens enough for v0.1 quality, or does v0.2 continue from the checkpoint?
- Does the 330 tok/s rate hold on a 10× longer run?

## 016 · v0.1 results; no duplicates to remove; other Bilge-9B chat models exist
**Date:** 2026-12-12 · **Stage:** Training / Data / Related work

**Question.** Did v0.1 improve on pilot 2, can the pool be trimmed to shorten v0.2, and where does Sezgi stand among other Bilge-9B derivatives?

**Run (V01).** Kaggle 2×T4, code `65228ff`, job `sezgi-v01`. Raw outputs: `docs/runs/v01/`.
| | Pilot 2 (P02) | **v0.1 (V01)** |
|---|---|---|
| Optimizer steps | 120 | **584** of 640 (time budget) |
| Tokens seen | 2.25M | **11.93M** |
| Training time | 1.9 h | 10.27 h |
| Throughput / peak GPU memory | 330 tok/s / 10.8 GB | 323 tok/s / 10.88 GB |

The time budget stopped training at step 584, so about 90 % of the sampled 20,703 conversations were seen (≈18,700). The plan of log 015 was too optimistic: it used pilot 2's 588 tokens per conversation, while the D04 sample averages 633, so a step takes longer. The learning rate had already decayed to 4.7e-6 (2.4 % of its peak). The adapter and the checkpoint with optimizer state were saved.

**Eval loss (200 val conversations).** 1.4745 (step 80), 1.4398, 1.4133, 1.3906, 1.3771, 1.3693, 1.3661 (step 560), **1.3654** (final). It fell at every evaluation. The flat end coincides with the decayed learning rate, so it does not show that more data would not help.

**Teacher-forced diagnosis.** D04 has a new val split, so the two runs were measured on different conversations. Absolute values are not comparable across runs; the base model on the same conversations is the reference.
| Set | Measure | P02 base → adapter | **V01 base → adapter** |
|---|---|---|---|
| general (64) | loss | 1.7746 → 1.6066 (−9.5 %) | **1.6164 → 1.3251 (−18.0 %)** |
| general (64) | `<|im_end|>` top-1 | 39.6 % → 92.9 % | 44.3 % → 92.2 % (n=167) |
| general (64) | `<tool_call>` top-1 | 25.0 % → 91.7 % (n=12) | 65.0 % → 95.0 % (n=20) |
| tool10k (40) | `<tool_call>` top-1, adapter | 92.2 % (n=103) | **100 %** (n=88) |
| tool10k (40) | `<|im_end|>` top-1, adapter | 97.5 % (n=40) | **80.0 %** (n=40) |

**Generations (greedy, penalty 1.0, 6 prompts).** 6/6 stop. The tool call is exact, the identity is Sezgi / Abdullah Doğan, the developer answer uses the correct voice (the log 014 fix works), and the math, checklist and river answers are correct. Six prompts are a smoke test, not a quality measurement.

**Negative finding.** On tool10k the end-of-turn token is the top prediction in 32 of 40 cases, against 39 of 40 in pilot 2. The sets differ and are small, so this may be noise, or the model may tend to add another call after the last one. The tool-calling evaluation must count extra calls.

**Duplicates: our assumption was wrong.** We had assumed that Marul contains near-copies whose removal would shorten v0.2. `scripts/measure_duplicates.py` compared all 110,650 conversations (without system turns; word 5-grams, MinHash LSH, exact Jaccard on the candidates). It found **no Marul, EuroMultiSynth or Tool10k row with similarity ≥ 0.7** to an earlier row. At ≥ 0.8 there are 203 rows: 72 Aya and 131 identity (repeated on purpose). The measure does not detect paraphrased templates. Decision: the data stays as it is.

**Related work (Hugging Face, checked 2026-12-12; model cards only, no model was run).**
| Model | Training (from its card) | Tool calling |
|---|---|---|
| merterbak/Mert-Bilge-9B-Instruct-TR | 122,094 conversations, ≈53M tokens, incl. 44,629 Marul | tool conversations removed |
| OrkhonAI/Tigin-9B-Instruct | full-parameter, 64,149 conversations | not seen in the part read |
| AlperKTS/KTS-Bilge-9B-Sohbet | QLoRA ≈28k examples + DPO ≈3.4k pairs | not stated |
| tekneenes/RaceOfTech-Bilge-9B-Instruct-v1 | QLoRA r=64, 29,164 examples, 13.9M tokens, code-heavy | not seen in the part read |
| aydndglr/aydn-Bilge-9B-Instruct-TR | QLoRA, 13,726 examples | stated as not trained |
| salihyesil59/Kagan-Bilge-9B | LoRA r=64, 7,466 conversations, Turkish reasoning | yes |

Consequences for our claims:
- Sezgi is **not** the first open chat model on Bilge-9B.
- The `repetition_penalty: 1.1` problem (F07) was also published by Tigin, KTS, RaceOfTech and Kağan. We found it independently, but claim no priority.
- Tigin's card also mentions foreign names in self-identification. F06 stays as our own measurement on the base model.
- None of the cards read shows a broad side-by-side comparison of these models. A Turkish tool-calling benchmark was not seen in them either; a proper literature search is needed before any claim of being first.

**Decisions.**
- Sezgi v0.1 and v0.2 stay non-thinking models. A thinking variant may follow as a separate model.
- Training stays on Kaggle. Evaluation runs on Colab, with Kaggle as the fallback, and every compared model runs in the same environment and settings.
- Quality-neutral speed-ups are decided after these results. v0.2 does not start before checkpoint resume across sessions is tested.

**Open questions.**
- How does v0.1 compare with the base model and the models above on the Turkish benchmarks and on tool calling?
- Is the lower end-of-turn rate on tool10k real?

## 017 · Evaluation harness for base, Sezgi and other Bilge-9B models
**Date:** 2026-12-12 · **Stage:** Evaluation

**Question.** How do we compare Sezgi with the base model and other derivatives fairly, on sessions that may be lost at any time?

**Method.** `bilgetr/evalsuite.py` (tasks and scoring), `scripts/evaluate.py` (runner), `notebooks/colab_eval.ipynb` (Colab), `scripts/make_colab_bundle.py` (private upload with code, adapter and data).
| Task | Items | Scoring |
|---|---|---|
| ARC-Challenge-TR | 1,172 | highest next-token logit among the choice letters |
| HellaSwag-TR | 1,554 | same |
| PIQA-TR (validation) | 1,838 | same |
| GSM8K-TR (test) | 1,319 | greedy generation, number after "Cevap:", else the last number |
| tools (Tool10k validation) | 40 | exact names and arguments, extra calls, valid JSON, stop |

- **Same conditions:** 4-bit NF4 with double quantization, fp16 compute, greedy decoding, repetition penalty 1.0, zero-shot, the same prompts, and fixed library versions. A model that publishes a chat template is run with it, including its default system prompt; the base model and Sezgi use our plain ChatML.
- **Resume:** answers are appended per batch and finished items are skipped. A restart with other settings is refused.
- **Record:** model revision, adapter hash, GPU and library versions are stored with the results, and 95 % Wilson intervals are reported.

**Limits.**
- The tools items come from a set Sezgi was trained on. They are in-distribution for Sezgi and will not support a claim against other models; an independent Turkish tool-calling set is still needed.
- The prompts are zero-shot chat prompts, so scores are not comparable with few-shot scores published elsewhere. The base model is at a disadvantage in this format.
- 4-bit scores can differ from BF16 scores.

**Checks.** 11 unit tests for number parsing and tool scoring. An end-to-end CPU run with a tiny random model covered all tasks, an adapter with tool-token rows, a published template, resume after a half-written line, and refusal of changed settings.

**Error found and fixed.** `parse_tool_calls` crashed when a model wrote valid JSON that is not an object (e.g. a list) inside `<tool_call>`. It now counts as an invalid call.

**Next.** A short Colab run with 8 items per task for Sezgi v0.1, the base model and Mert-Bilge. It checks memory, speed and the output format only; 8 items say nothing about quality. The size of the full run is set from the measured speed.

**First Colab attempt (same day).** Only Mert-Bilge ran. Sezgi and the base model stopped before loading with `401 gated repo`: Bilge-9B-base needs an authenticated Hugging Face account, and the notebook had no login step. Our training jobs never met this, because they read a mirror on Kaggle. Our first guess, too little RAM for the single 18 GB file, was wrong as the cause; whether that file loads on free Colab is still untested. Fixes: the token is read from Colab's secrets and access is checked first, a failed model now stops the notebook, logs are kept on Drive, and the model revision is pinned and recorded. Mert-Bilge loaded and ran on the free T4 (GSM8K-TR: 8 items in about 14 s). Its 0/8 on tools is partly format: it often named the right tool, but in a plain JSON block without the `<tool_call>` tags. The full run must score tool choice and output format separately.

## 018 · Colab smoke run: the setup works; Tool10k references contain invented arguments
**Date:** 2026-12-12 · **Stage:** Evaluation / Data

**Run (E01).** Free Colab T4, 8 items per task, settings of log 017. Raw outputs and logs: `docs/runs/colab_smoke/`.
| Correct of 8 | Base | Sezgi v0.1 | Mert-Bilge |
|---|---|---|---|
| ARC-TR | 5 | 6 | 4 |
| HellaSwag-TR | 3 | 4 | 4 |
| PIQA-TR | 8 | 8 | 7 |
| GSM8K-TR | 6 | 6 | 5 |
| tools (exact) | 0 | 0 | 0 |

Eight items cannot rank models; the confidence intervals overlap almost fully. What the run does show:
- The single 18 GB file loads on free Colab (639 s with the download, 83 s from cache). Peak GPU memory: 9.2 GB base, 10.4 GB Sezgi.
- GSM8K-TR takes 2.5 s per item for Sezgi and 8.3 s for the base model, because one answer that does not stop holds the whole batch until the token limit.

**Finding: the tools test is not valid as built.** Exact match was 0/8 for every model, so we read the outputs. Sezgi used the right format and stopped in 7 of 8, but the references often require values the user never gave: e.g. the request "add escape characters to the JSON data" contains no data, while the reference uses a made-up person "John, 30". A model that asks for the missing data, as our own system prompt demands, would be marked wrong.

`scripts/measure_ungrounded_args.py` searched each reference argument value in the earlier turns and the tool definitions of the training pool (D06).
| | Tool10k | Marul |
|---|---|---|
| Conversations with at least one value not found | **74 %** (2,911/3,960) | 61 % (7,410/12,195) |
| Calls where most values are not found | **54 %** | 26 % |
| Values not found | 67 % | 33 % |

This is a lexical proxy and an upper bound: inferred values count as not found. In 12 random Marul examples the missing values were mostly legitimate (search queries, resolved dates, result counts). In 12 random Tool10k examples most were invented data (lists, file names, URLs).

**Model errors seen in Sezgi's 8 tool answers:** extra calls in 3, invented argument values similar to the training style, and one answer that repeated a country list until the token limit. The extra calls support the concern of log 016. The invented values match what Tool10k teaches, but the other models also invent values on these prompts, so the cause is not proven.

**Decisions.**
- The Tool10k items are dropped from model comparison. An independent Turkish tool-calling test is needed, with answerable requests, requests with missing information (the right action is to ask) and requests that need no tool.
- Main run next: all ARC-TR, HellaSwag-TR and PIQA-TR items, and a fixed 400-item subset of GSM8K-TR, for the three models.

**Open question (needs the user's decision before v0.2).** Should the Tool10k conversations with invented arguments stay in the pool? They are 3.6 % of all conversations but about 29 % of all tool calls. This revisits the decision of log 016 to leave the data unchanged.

## 019 · An independent Turkish tool-calling test with paired incomplete requests
**Date:** 2026-12-12 · **Stage:** Evaluation

**Question.** Does a model call the right tool when it has everything it needs, ask when one value is missing, and stay silent when no tool fits? The Tool10k items could not answer this (log 018).

**Related work checked first.**
- **MASSIVE-Agents** (Findings of EMNLP 2025, 52 languages) already covers Turkish function calling with 1,163 items. It removes incomplete, multi-turn and multi-function utterances, and its prompt says "Do not ask any clarifying questions".
- **When2Call** (NAACL 2025) tests the choice between calling, asking and declining, in English.
- **bilalabic/turkish-tool-calling** (Hugging Face) is a machine translation of xLAM and When2Call with clarification and unavailable-tool labels. Its card reports no human review, according to our automated reading of the page.

So we make no "first Turkish tool benchmark" claim. Ours differs by being written directly in Turkish and by pairing each complete request with an incomplete one.

**Design (D07).** 160 items, 33 tools, 3 to 4 tools offered per item. Source: `scripts/build_tooltr.py`; readable list: `eval/tooltr/REVIEW.md`.
| Category | Items | Right action |
|---|---|---|
| full | 50 | one exact call |
| missing | 50 | ask for the one value removed from the paired request; same tools |
| multi | 15 | two independent calls |
| none | 30 | no call: 15 ordinary questions, 15 requests that no offered tool can do |
| followup | 15 | 8: call after the user supplies the value; 7: answer from a tool result |

- **Main metric:** pair accuracy, i.e. both requests of a pair right. "Always call" and "never call" both score 0.
- **Action, tool, arguments and format are scored separately.** A correct call in plain JSON counts as correct; only the format score is lost. This answers the problem seen with Mert-Bilge in log 017.
- **Strict parts:** argument types follow the schema, extra calls and extra arguments are errors. Text is compared without case, diacritics and punctuation.

**Leakage check** (`eval/tooltr/leakage.json`). None of the 33 tool names and none of the requests (3 words or longer) occurs in our training pool. Of 569 word 5-grams 5 occur, all everyday phrases such as "20 ekim saat 15 00". In the first draft 10 tool names and one greeting did occur; they were replaced. Marul covers similar everyday domains, so the test is independent in content but not in topic.

**Limits.**
- The items were drafted with an AI assistant and still need a human review before results are published.
- "Asked for the missing value" is decided with key word stems. Every such answer must be read before a score is reported.
- For "none" items only the absence of a call is checked. A false claim such as "done, I changed it" must be found by reading.
- The system prompt is the one Sezgi was trained with, which favours Sezgi. With 50 pairs the 95 % interval is about ±14 points.

**Checks.** 9 new unit tests (31 in total pass), including perfect answers for all 160 items and a never-calling model that passes 0 of 50 pairs. The generated notebook's code was unpacked and run on CPU with a tiny random model. Not yet run on Colab or with a real model.

**Next.** Run `outputs/colab/colab_tools.ipynb` for the three models after the main benchmark run. The result informs the Tool10k decision of log 018.

## 020 · v0.2 preparation: continuing a run across sessions, exact token count, a quality-neutral speed-up
**Date:** 2026-12-12 · **Stage:** Training

**Question.** The full pool does not fit into one Kaggle session. Does a run that is stopped and resumed give the same model as an uninterrupted one, how long will v0.2 take, and can it be made faster without changing the result?

**Resume check on CPU.** `scripts/check_resume.py` trains a tiny model twice with two processes for 24 steps: once without a break, once stopped at steps 9 and 17 and continued in new processes.
| | Result |
|---|---|
| Examples seen at each step | identical; 192 of 192 micro-batches distinct, none skipped or repeated |
| Final weights, split vs uninterrupted | identical (relative difference 0.0) |
| Control: optimizer and random state deleted before resuming | relative difference 0.62, so the check detects a broken resume |
| Resuming with a changed learning rate | refused |

**Safeguards added to the training code.** A fingerprint of data, settings, world size and main library versions must match before a run continues. Each step records which examples it used. Kaggle jobs use pinned library versions; v0.1 did not, and its `accelerate` version is unknown. `scripts/kaggle_chain.py` starts one session after the other.

**Exact size of the pool.** 110,650 conversations, **70.47M tokens** (2,048 limit): Marul 60.66M, EuroMultiSynth 6.26M, Tool10k 3.23M, Aya 0.30M, identity 0.02M. At v0.1's 323 tokens/s this is about 61 hours, more than two weekly Kaggle quotas of 30 hours.

**Speed-up candidate.** Gradient checkpointing saves memory by recomputing activations. Switching it off for short sequences changes only memory and time: on CPU the gradients were exactly equal. 77 % of all tokens are in conversations of at most 1,024 tokens. GPU time and memory are not measured yet (`scripts/bench_speed.py`).

**Status.** The same resume check on two GPUs and two real Kaggle sessions (`resume_a`, `resume_b`) is waiting in Kaggle's queue; the speed benchmark follows. Both results will be added in a later entry. The equality above was shown on CPU with a tiny model only.

## 021 · Main benchmark run: Sezgi v0.1, the base model and Mert-Bilge
**Date:** 2026-12-12 · **Stage:** Evaluation

**Question.** How does v0.1 compare with the base model and with another chat model built on the same base?

**Run (E02).** Free Colab T4, settings of log 017, all 4,964 items finished for each model. Because all models answered the same items, differences are tested on the items where two models disagree (exact McNemar test, `scripts/compare_evals.py`). Raw answers and full numbers: `docs/runs/colab_main/`.
| Accuracy, % | Items | Base | Sezgi v0.1 | Mert-Bilge |
|---|---|---|---|---|
| ARC-TR | 1,172 | 52.4 | **60.1** | 59.9 |
| HellaSwag-TR | 1,554 | 47.4 | 60.5 | **68.7** |
| PIQA-TR | 1,838 | 62.2 | 70.3 | **70.8** |
| GSM8K-TR | 400 | 55.5 | 65.0 | **66.0** |
| Mean of the four | | 54.4 | 64.0 | 66.4 |

| Difference in points [95 % interval] | Sezgi − base | Sezgi − Mert-Bilge |
|---|---|---|
| ARC-TR | +7.7 [+4.4, +10.9], p < 0.001 | +0.2 [−2.4, +2.7], p = 0.95 |
| HellaSwag-TR | +13.1 [+10.4, +15.9], p < 0.001 | **−8.2 [−10.3, −6.0], p < 0.001** |
| PIQA-TR | +8.2 [+5.9, +10.5], p < 0.001 | −0.4 [−2.4, +1.5], p = 0.70 |
| GSM8K-TR | +9.5 [+3.8, +15.2], p = 0.002 | −1.0 [−5.7, +3.7], p = 0.76 |

All differences called significant here stay significant after a Bonferroni correction for the 12 comparisons.

**Findings.**
1. **No measurable difference from Mert-Bilge on ARC, PIQA and GSM8K, and clearly worse on HellaSwag.** An undetected difference is not proof of equality: the intervals allow about ±2.5 points on ARC and PIQA and ±5 on GSM8K. Mert-Bilge was trained on ≈53M tokens according to its card, v0.1 on 11.9M.
2. **The gain over the base model in this setup is not all knowledge.** BİLGEM reports 58.40 on HellaSwag-TR and 72.91 on PIQA-TR for the base model; our zero-shot chat prompt gives it 47.4 and 62.2. The published PIQA score is above Sezgi's 70.3. BİLGEM's protocol is not known to us, so the numbers cannot be compared directly, but part of the gain is probably learning to answer in this format.
3. **On GSM8K the gain is largely about stopping.** The base model stops in 66 % of its answers, Sezgi in 99 %. Often the base model repeats the question or continues after its answer. If the first stated answer is scored instead of the last, the base model reaches 61.3 % and the difference shrinks to +3.8 points [−1.6, +9.1], p = 0.20.
4. **Letter preferences.** Sezgi answers C in 657 of 1,554 HellaSwag items (correct: 422) and D in 444 of 1,172 ARC items (correct: 285). Mert-Bilge also overuses D on ARC (450). This may cost accuracy; how much is not measured.

**Why HellaSwag differs: not known.** Candidates are the amount of training (4.4 times more tokens), different data (59,715 Atlas conversations, which we excluded because of their origin), Sezgi's preference for C, and overlap of Mert-Bilge's training data with the benchmark, which its card does not discuss and which we have not checked. We make no claim about any of them.

**Limits.** 4-bit, zero-shot, one prompt per task, and a 400-item subset of GSM8K-TR. Mert-Bilge ran with its own template and default system prompt, the other two with plain ChatML. Our data was checked for verbatim overlap with these benchmarks (log 007). No conclusion about chat quality or tool calling follows from this run.

**Decisions.**
- v0.1 is not presented as the best Bilge-9B chat model.
- Before claiming a gain over the base model, the multiple-choice tasks are also measured in a way that suits a base model (few-shot prompts).
- The same 4,964 items are used for v0.2, so the effect of more training can be tested item by item.

**Open questions.**
- Does training on the full pool close the HellaSwag gap?
- How do the three models compare on our tool-calling test (log 019)? That run is next.

## 022 · Two errors caught before v0.2 and the release: resuming crashed, and the merge check measured the wrong thing
**Date:** 2026-12-12 · **Stage:** Training / Release

**Question.** Does a run split over two real Kaggle sessions equal an uninterrupted one (open since log 020)? Is the merged model the same model as base + adapter?

**Resume check on two T4 GPUs (T02).** 12 steps without a break against 6 + 6 steps in two sessions.
1. **The first attempt failed.** Session 2 crashed at its first step with "invalid argument" in bitsandbytes' C code. Cause: the paged 8-bit AdamW marks its state tensors with `is_paged`. The mark survives saving and loading, but the loaded tensors are ordinary CPU memory, and the prefetch call rejects them. The CPU check of log 020 could not see this, because CPU runs have no paged memory.
2. **Fix.** `restore_paged_state` in `scripts/train_sft.py` copies the 216 loaded state tensors back into paged memory, value for value (unit test: `tests/test_paged_state.py`).
3. **Result after the fix.** Same examples at every step on both ranks, and **final adapter and tool-token weights identical (relative difference 0.0)**. The logged loss at step 10 differs (1.619 against 1.648), because the resumed session averages over steps 7–10 and the uninterrupted one over steps 6–10.

**Merge check (T03).** The first export stopped at its own limits: top-token agreement 94.3 % and 97.2 % (limit 95 %), KL 0.025 and 0.024 (limit 0.01). The limits were kept and the measurement was examined. Both sides had been computed in bf16, so arithmetic noise was counted as a merge error. `scripts/export_merged.py` now computes in float32, block by block so that the model fits into 30 GB, and uses 473 positions of 6 conversations:
| Compared with base + adapter in float32 | Same top token | Mean KL |
|---|---|---|
| base without the LoRA update (scale: what the adapter changes) | 62.2 % | 0.968 |
| base + adapter, computed in bf16 | 89.0 % | 0.0187 |
| merged, not rounded | 100 % | 0.000000 |
| merged, rounded to bf16 | 99.8 % | 0.000038 |
| merged, rounded to f16 | 99.8 % | 0.000001 |

- The merge is exact, and rounding the weights costs almost nothing. The first failure came from computing in bf16 on the CPU.
- **A second gap in the check.** On a tiny model, an update deliberately applied at 90 % strength passed the prediction test. The script therefore also compares every merged weight with base + update and allows only rounding error. Both deliberate errors (90 % strength, zeroed tool-token rows) are now caught; all 252 layers of the real model pass.

**GGUF.** f16 intermediate, then Q4_K_M (5.53 GB), llama.cpp 65c49a2 with its Bilge pre-tokenizer. 4 of 4 test texts are tokenized as by the original tokenizer, and the identity answer is correct. The quality loss from Q4_K_M is not measured.

**Also found.** On Kaggle, transformers downloads unpinned optimized layers ("hub kernels") at load time. Two processes doing so at once crashed the first tool test run (log 023), and the same can happen in two-GPU training. `USE_HUB_KERNELS=0` switches this off.

**Decisions.**
- v0.2 may be split over sessions. It runs with the fix and without hub kernels.
- f16 is the intermediate format for GGUF files.

**Limits.** One resume at step 6 of 12, with the v0.1 settings. Evidence of the first failure: Kaggle `sezgi-resume-b` version 1 and `sezgi-v01-gguf` version 1.

**Open questions.**
- The speed benchmark (log 020) is still waiting in Kaggle's queue.
- Does computing in bf16 instead of f16 change the measured scores? All our evaluations compute in f16.

## 023 · Turkish tool-calling test: Sezgi v0.1 calls tools well, but cannot refrain from calling
**Date:** 2026-12-12 · **Stage:** Evaluation

**Question.** The three questions of log 019: call when everything is known, ask when a value is missing, stay silent when no tool fits.

**Run (E03).** Kaggle T4 (Colab's free GPU limit was reached), settings of log 017, 160 items for each model, item files verified by checksum. Raw answers and all numbers: `docs/runs/tooltr/` (`scripts/compare_tooltr.py`).
| Correct | Items | Base | Sezgi v0.1 | Mert-Bilge |
|---|---|---|---|---|
| full: exact call | 50 | 2 | **43** | 7 |
| missing: ask (automatic score) | 50 | 30 | **1** | 26 |
| **pairs: both right (main metric)** | 50 | 2 | **1** | 4 |
| multi: two calls | 15 | 0 | **11** | 1 |
| none, ordinary question | 15 | 15 | 11 | 15 |
| none, no tool can do it | 15 | 11 | **0** | 13 |
| followup | 15 | 1 | 11 | 5 |
| All | 160 | 59 | 77 | 67 |

Sezgi − Mert-Bilge: full +72 points, multi +67, missing −50, none −57 (exact McNemar, each p ≤ 0.002). Over all items +6.2 points, p = 0.36. **All three models fail the main metric.**

**Findings.**
1. **Sezgi v0.1 is the only one of the three that calls tools reliably.** It chose the right tool in 50 of 50 complete requests and wrote the exact call in 43. The format was correct in all 73 calls of the "full", "multi" and "supplied value" items, and every answer stopped.
2. **It calls almost always.** It tried a call in 49 of 50 incomplete requests and in 15 of 15 requests that no tool can do. This could do harm in a real application: "upgrade my subscription" became `abonelik_iptali` (cancel subscription), and "send Zeynep money" became a transfer of an invented 1,000 TL.
3. **Dates.** 6 of the 7 errors on complete requests are dates worked out wrongly from a weekday; the seventh is the date format.
4. **The automatic score for "missing" favours the other two models.** It looks for a request and a key word, so some answers that invent the value pass. Example: Mert-Bilge assumes 5 l/100 km and calculates the fuel cost. After reading the replies of the other two models to all 50 items, about 15 of Mert-Bilge's 26 and about 14 of the base model's answers really ask the user. For Sezgi the count stays at 1. The order of the models does not change.
5. **A high "none" score is not skill in itself.** Mert-Bilge tries a call in only 22 of 160 items, and often describes the call or writes the arguments without the tool name. The base model rarely stops (26 of 160).

**Likely cause: not proven.** The system prompt tells the model to ask when a value is missing. The training data shows the opposite: Tool10k's reference calls often contain values the user never gave (log 018). Too few examples of refusing or asking is the second candidate. A training run with changed data is needed to separate them.

**Limits.** The automatic scores are the ones fixed before the run; the hand count was made afterwards by one reader who knew the model names, and base-model answers that continue for hundreds of tokens were judged by their first reply. The items still need the author's review. The prompt format is Sezgi's own, which is a disadvantage for the others. A first Sezgi run, with hub kernels on, gave the same verdict on all 160 items (4 texts differ).

**Decisions.**
- v0.1 is presented as a chat preview. The model card states that it invents missing values and calls tools that do not fit, and that its calls must not be executed without confirmation.
- No claim of being better overall at tools than Mert-Bilge.
- Before v0.2, the author decides on the tool-calling data with counts and examples at hand. This test is not used as training data.

**Open questions.**
- Which data change teaches asking and declining without losing the 43 of 50?

## 024 · Tool data for v0.2: Tool10k teaches inventing, so only its verifiable part stays
**Date:** 2026-12-12 · **Stage:** Data

**Question.** Does the training data teach the over-calling measured in log 023, and what should change for v0.2?

**Audit (D08).** `scripts/audit_tool_args.py`, read-only, over all tool conversations of the v0.1 training pool:
| | Marul | Tool10k |
|---|---|---|
| Tool conversations | 15,915 | 3,960 |
| Calls at once | 10,192 | **3,960 (all)** |
| Text first, calls later | 2,003 (1,562 with a question) | 0 |
| Never calls | 3,720 | 0 |
| Required value of an immediate first call not found in the conversation | 501 (4.9 %) | 1,567 (39.6 %) |

**Findings.**
1. **The two sources teach opposite behaviour.** Example from Tool10k: the user asks to reverse "a DNA sequence I have" without giving it, and the reference calls the tool with `ATCGATCG`. Marul asks for the card number before it looks up a card balance.
2. **Roughly 60 % of the Tool10k conversations contain invented values.** This is an estimate from reading random samples: about 22 of 25 flagged conversations, 10 of 15 unsure ones and 4 of 24 clean-looking ones. One reader judged them. The 16 flagged Marul rows that were read were mostly legitimate (dates, airport codes, number words).
3. **Correction to log 023.** It named too few examples of asking or refusing as the second candidate cause. That is now less likely: Marul has about 2,000 conversations with text before the call and 3,720 without any call. v0.1 saw about a fifth of the pool.

**Options shown to the author, with 55 randomly chosen examples.** Keep everything; keep only the conversations in which every argument value can be found; drop only the clearly flagged ones; drop all of Tool10k.

**Decision (author).** Keep only the verifiable part. `scripts/filter_tool10k.py`: Tool10k 3,960 → **1,049**, pool 110,650 → **107,739** (−2.6 %). All other sources pass through byte for byte and in the same order; the validation file is unchanged, so its loss stays comparable with v0.1. Report: `docs/data_filter_v02.json`.

**Cost.** The rule is lexical and strict. By the estimate above, about 600 good conversations are dropped too, and a few invented ones stay. Conversations with parallel calls fall from 2,810 to 437 in Tool10k; Marul adds 1,229. The "multi" score of the tool test (11 of 15) has to be watched.

**Limits.** That this data causes the over-calling is plausible, not proven. v0.2 also sees far more data than v0.1, so an improvement could not be credited to this filter alone; separating the two needs its own training run.

**Also found.** The built-in chat page of llama.cpp (b13171) sends the definitions of its own browser tools with every message. "merhaba" became a prompt of 2,286 tokens, and the conversation grew until the 4,096-token context was full. With a chat template that ignores tools, the same message is 9 tokens. The release notes for the GGUF must mention this.

**Open questions.**
- Does v0.2 ask for missing values while keeping exact calls (43 of 50) and parallel calls (11 of 15)?

## 025 · The author's chat trial of v0.1: fluent, but thin, weak at multi-step arithmetic and poor at taking corrections
**Date:** 2026-12-12 · **Stage:** Evaluation

**Question.** How does v0.1 feel in ordinary Turkish chat, and where do its weaknesses come from?

**Trial (E04).** The author asked 23 questions of their own choosing on a PC (GGUF Q4_K_M, llama.cpp chat page, temperature 0.6, no system prompt set by us). The assistant that helps with the project sorted the answers afterwards: **6 good, 10 partly good, 7 bad.** One judge, no second reading, not a benchmark.
| Group | Examples |
|---|---|
| Good | weekday after 100 days; race riddle; correcting a sentence; a vegetarian dinner over two turns (it refused a meat-broth soup for the vegetarian); discipline tips with a follow-up; weekend on a small budget |
| Partly | 5 people, president and deputy: 20 is right, but after two objections it accepts the wrong 10; Orkhon inscriptions: calls Bilge Kağan the founder; a false premise (Mehmed II sends an expedition in 1485, after his death) is doubted but not corrected; "explain in 3 sentences" gets 2 |
| Bad | bus problem (right: 10 passengers) wrong twice; the word "simit" used although forbidden, and the same text again after the complaint; the idiom "sinek avlamak" (business is dead) explained wrongly and not accepted when corrected; "white reflects less sunlight"; The King's Speech dated 2012 (it is from 2010); an incoherent note to a neighbour; a thin recipe, repeated word for word when a better one was asked for |

**Where it comes from: what was checked.**
1. **Repeating is not copied from the data.** Of 3,354 turns in the pool that look like an objection or a correction (word search, many are not real objections), none is answered with the identical text.
2. **The short answers are not typical of the data either.** First answers in Marul chats have a median of about 100 words; the trial answers were mostly 20 to 60. Aya's answers are short (median 32 words), but Aya is 3 % of the pool. The cause is not known.
3. **Answers vary a lot between draws.** With greedy decoding the recipe question gave 107 words instead of about 30, but a recipe that needs an oven although the question excluded it. With a system prompt that asks for complete, step-by-step answers, the recipe was right and the Linux answer more useful; the bus problem stayed wrong. Three questions, one draw each: a hint, not a result.
4. **Arithmetic is under-represented.** About 6,000 of 107,739 conversations contain at least two written calculations. EuroMultiSynth has 10,448 Turkish maths conversations with the top judge score; our cap of 12,000 rows over all topics let only 537 into the pool.
5. **More general data alone will probably not repair arithmetic.** Mert-Bilge trained on about 4.4 times as many tokens and scores 66.0 % on GSM8K-TR against 65.0 % for v0.1 (log 021, p = 0.76).

**Limits.** The 4-bit file was used; how much of this is due to quantization is not measured.

**Decisions.**
- Before v0.2 starts, the unused maths conversations are checked for correctness and overlap with GSM8K-TR, and the author decides with counts and examples.
- These 23 questions are asked again with v0.2 as a before/after comparison. They are not used for training.

**Open questions.**
- Is the repetition caused by quantization, by the short training, or by the sampling settings?
- Release v0.1 as a preview, or wait for v0.2? The author decides.

## 026 · v0.2 data: checked maths and verifiable instructions added; a GSM8K translation rejected for its unknown translator
**Date:** 2026-12-12 · **Stage:** Data

**Question.** Which data can address the weaknesses of log 025 (arithmetic, ignored constraints) without adding errors, test questions or unclear sources?

**Sets built (D09), `scripts/build_extra_v02.py`, counts in `docs/data_extra_v02.json`.**
| Set | Rows | How it was made | Used |
|---|---|---|---|
| math | 4,133 | unused EuroMultiSynth maths rows with the top judge score; 16 with a wrong simple calculation and 112 with a suspicious volume-weight formula dropped; e-commerce and travel capped at 700 each | yes |
| rules | 2,925 | unused EuroMultiSynth answers that already satisfy a checkable rule (word limit, number of items or paragraphs, a forbidden or required word, plain text); the rule is added to the question, so the answer obeys it by construction | yes |
| gsm8k | 5,874 | training split of GSM8K in the NovusResearch translation (MIT), numbers and calculations checked against the English original | **no** |

**Findings.**
1. **Raw maths data would have taught a formula error.** 71 % of the 9,904 unused maths rows are about e-commerce or travel budgets, and several shipping solutions contain the same mistake ("24.000 / 30 = 80", correct: 800).
2. **The GSM8K translation was approved and then withdrawn.** The author approved all three sets. While writing this entry we noticed that the dataset does not say who or what translated it. Our provenance rule (`docs/DATA_LICENSES.md`) excludes data from undisclosed generators, so it is not used. The check should have come before the proposal.
3. **BİLGEM's own GSM8K translation is not used for training either.** Its license (MIT) would allow it, but its card says it is meant only for evaluation.

**Result.** 107,739 + 7,058 = **114,797 conversations, 71.4M tokens**, no duplicate questions and no row above 2,048 tokens. No 13-word overlap of the additions with ARC, GSM8K, HellaSwag or PIQA-TR. The SHA-256 of the file is in `docs/data_v02.json`. At v0.1's speed this is about 60 hours.

**Limits.** Only simple "a op b = c" calculations were checked, so wrong reasoning can remain. The rules are mostly about form; they do not teach letter-level constraints. There is still no school-type word problem set and no set for correcting false premises.

**Also found.** Two GPU jobs stayed in Kaggle's queue for hours (the first for about two and a half hours until it was cancelled) while a CPU job finished in under four minutes. The speed benchmark was therefore also prepared for Colab (`scripts/make_colab_bench.py`). The setting it decides changes time and memory only and may differ between sessions, so it does not block the training.

**Next.** Translate the GSM8K training split ourselves with an openly licensed model (Apache-2.0), check the numbers automatically, show samples to the author, then decide.

## 027 · v0.2 training plan: one run over several sessions that measures its own speed first
**Date:** 2026-12-12 · **Stage:** Training

**Question.** How can v0.2 start without waiting for the separate speed benchmark, and how much of the 71.4M tokens fits into the GPU hours we have?

**Plan (prepared, not started).** `scripts/v02_session.py`, Kaggle jobs `v02_s1` to `v02_s5`.
1. **Session 1 measures first.** It runs `scripts/bench_speed.py` and switches gradient checkpointing off up to the longest measured length that is faster, peaks at 12 GB or less and gives the same gradients. If the gradients differ, the speed-up is not used.
2. **The measured speed fixes the size of the run once.** The step count is chosen to fit 46 training hours. Without any speed-up this is about 75 % of the pool; the whole pool needs a speed-up of about 1.34 times. Later sessions follow the stored plan, because the learning-rate schedule covers the whole run.
3. **Small sets are never thinned out.** `scripts/order_v02.py` puts the identity, checked tool, maths and rules rows (8,331) first and the rest in random order; the run uses the first N rows. The rows are the same 114,797 as in log 026, only the order is new (`docs/data_v02_order.json`).
4. **Crash handling.** If training stops with an error, it continues once from the last checkpoint (every 50 steps) with checkpointing always on, as in v0.1.
5. Every session checks the SHA-256 of the data before it starts.

**Checks.** 42 tests pass. The data set now keeps token ids in compact arrays; on 3,000 rows ids and labels are identical to the old code. The split-run check with a tiny model on CPU gives identical weights again (difference 0.0, control 0.77), this time with one process only: two processes could not be started on the Windows PC. The two-GPU case was verified before this change (log 022).

**Limits.** The speed estimate assumes that v0.1's 323 tokens/s scales with the benchmark's time per sequence length. The new session script has not run on a GPU yet. 46 hours are available by 21 December only if two to three sessions finish before the quota resets on 19 December.

**Also found.** The speed notebook for Colab failed for the author: Bilge-9B-base is a gated model and the notebook did not log in. Fixed; it now reads the token from Colab's secrets.

**Next.** With the author's approval: upload the data as a private Kaggle dataset and start session 1.

## 028 · Training moves to a Colab A100: speed measured, and our own GSM8K translation tried
**Date:** 2026-12-12 · **Stage:** Training, data

**Question.** The author now has 200 Colab compute units. What does the whole v0.2 pool (71.4M tokens) cost on a Colab GPU, with which setting, and can we make our own GSM8K translation of known origin (log 026 rejected the existing one)?

**Speed (A100, 80 GB, real model, batches with the length distribution of the v0.2 data, `scripts/bench_config.py`).**

| Base weights | Batch 2 | Batch 4 | Batch 8 |
|---|---|---|---|
| 4-bit (QLoRA, as in v0.1) | 2,120 tokens/s | 2,302 | 2,113 |
| **Unquantized, bf16** | 2,603 | **2,653** | 2,392 |

- Unquantized weights are faster and avoid the 4-bit rounding of the base model, so nothing is traded away. Batch 16 does not fit.
- At 2,653 tokens/s the whole pool takes about **7.5 hours**; one T4 run of v0.1 reached 323 tokens/s. The Kaggle plan of log 027 (several sessions, perhaps 75 % of the pool) is kept only as a fallback.
- Colab showed **13.1 units per hour** for this GPU. We had assumed 8.9 from user reports, so the "67 units" the script printed is wrong: the run costs about **98 units**, plus start-up, validation and checkpoints.

**Translation trial.** Training split of `openai/gsm8k` (MIT), Gemma 4 (Apache-2.0). The program checks that every number is kept; the final answer is copied, not translated.

| Model | Accepted by the checks | Where |
|---|---|---|
| Gemma 4 12B, 4-bit | 27 of 30 | Kaggle CPU |
| Gemma 4 26B, 4-bit | 30 of 30 | Kaggle CPU |
| **Gemma 4 26B, 8-bit** | 38 of 40 | Colab A100 |

Reading them: the 26B model writes more natural Turkish than the 12B; the 8-bit version no longer showed the small misspellings of the 4-bit one ("Toplamde", "Kasede"). Of the 38 accepted items, three still have a language fault that a number check cannot see: "three-eighths" became "üç sekizde biri", "mixtape" became "miks tepisi", and one game description is clumsy. The two rejected items read correctly. The reading was done by one reader.

**Problem found.** The translation ran at 47 tokens/s, which would have meant about 9 hours and 115 units for all 7,473 items. The likely cause is the forced JSON output: its grammar check runs on one CPU core while the GPU waits. With a tiny model on the local PC the same option reduced the speed from about 480–700 to 130–150 tokens/s. Changes: JSON is now asked for but not forced (malformed answers are repeated), two copies of the model run side by side, the job stops by itself after 100 items if the whole would take more than 2.5 hours, and the prompt and the checks cover the fraction error.

**Limits.** The speed is from single steps per batch shape, not from a long run; optimizer steps, validation and saving are not included. G4 was not available and is not measured. The new translation settings have run end to end only with a tiny local model.

**Next.** Translate the whole split, filter it against the evaluation sets, show counts and samples, then decide on adding it. Short runs to choose the LoRA size. The main run starts only with the author's approval.

## 029 · Our GSM8K translation filtered, and a Colab run that survives a lost session
**Date:** 2026-12-13 · **Stage:** Data, training

**Question.** Is our own translation of the GSM8K training split good enough for v0.2, and can an 8-hour Colab run be interrupted without harm?

**Translation.** Run on Kaggle's free T4 ×2 instead of Colab units, 118 tokens/s. The 8-bit model did not start on the two T4s, so the script fell back to the **4-bit** Gemma 4 26B (Google's QAT version). All 7,473 items were translated; 6,962 passed the automatic checks.

**Filter (`scripts/build_gsm8k_tr.py`, counts in `docs/data_gsm8k_tr.json`).**

| Removed | Items |
|---|---|
| Number, format or language check of the translation | 511 |
| Misspelled words or wrong suffixes (word list from a comparison with the v0.2 vocabulary) | 129 |
| "burns 50 miles per gallon" | 7 |
| The final answer does not appear in the solution | 11 |
| Close to a GSM8K test question, or overlap with a benchmark | 12 |
| **Kept** | **6,803** |

Reading 45 random items next to the English: the Turkish is natural and the mathematics is kept. Two faults that no check sees: one sentence with subject and object exchanged, and one wrong suffix (its pattern was then added to the filter). Some solutions are flawed in the original too. This was one reading inside the project, not an independent evaluation.

**Effect on the data.** A candidate file with these rows holds 121,600 conversations and 72,377,527 tokens (+1.3 %); all earlier rows are unchanged. **Approved by the author on 2026-12-13**, so this is the v0.2 training file (checksums in `scripts/v02_sha256.json`, composition in `docs/data_v02_order.json`).

**Training on Colab (`scripts/colab_train.py`, `scripts/make_colab_train.py`).** Training writes to the local disk; every finished checkpoint is copied to Google Drive with a marker holding the file sizes, so a half-copied one is never used. A new session continues from the newest complete checkpoint; a crash is retried once. Settings from log 028 (unquantized, bf16, batch 4 × 8) and a full-precision AdamW instead of the 8-bit one, because the GPU has room for it.

**Check.** The real training script with a tiny model on CPU, 16 steps: killed at step 13, and stopped at step 12 with the local disk deleted. Both end with exactly the weights of the uninterrupted run (difference 0.0).

**Limits.** bf16 training with the real model has not run on a GPU beyond the speed test. The short comparison (LoRA r=16 and r=64, 200 steps each) therefore comes first and includes a planned interruption. 200 steps can underestimate the larger rank. Training on GSM8K-style data can raise the GSM8K-TR test score by familiarity with the style; the model card has to say so.

**The comparison moved to Kaggle.** On 13 December Colab offered neither an A100 nor a G4. The two short runs therefore go side by side on two free T4s (job `rank`, `scripts/make_rank_data.py`): same 6,424 conversations, 200 steps, but a 4-bit base and fp16, and without the GSM8K rows. The planned interruption with the real model on Colab is not covered by this.

**Same day: an L4, and what our interruption test had missed.** Colab later gave an L4, so the notebook now adapts to the GPU: it measures the speed first and uses the fastest setting that fits (first result on the L4: 4-bit, batch 1, 494 tokens/s, about 41 hours for the whole pool). Then the internet connection dropped. The speed test finished on the Colab machine, but training never started, because Colab queues the cells of "run all" in the browser. Our tests had covered a lost machine, not a lost browser. The whole job now runs as one process on the Colab machine (`scripts/colab_bg.py`, `scripts/colab_job.py`); the notebook cell only follows its log and finds the running job again. Tested on Linux with stand-ins for the GPU work: with the cell killed, the job went on, a second start followed it instead of starting another one, and the machine was given back at the end. First start on Colab itself (13 December, an A100 with 40 GB, 9.59 units per hour): the job runs, but its output did not appear under the cell, because a notebook does not show what a child process writes by itself. The output now goes through a pipe and `print`.

**Next.** The result of the comparison, then the main run after a separate approval.

## 030 · Our own Turkish skill test: 300 questions fixed before v0.2 exists
**Date:** 2026-12-13 · **Stage:** Evaluation

**Question.** Benchmarks with fixed options say little about how the model talks, follows rules or admits that it does not know something. How do we measure that for v0.1 against v0.2, fairly and in Turkish?

**What was built (`eval/sezgitest/`).** 30 questions each on: rules and formats, reasoning and maths, Turkish language and culture, honesty (invented things, false premises, pressure, unclear requests), several turns, reading a given text, code, safety and over-refusal, everyday use, identity and general knowledge. The first eight follow a test framework that the author brought; the last two were added. The author's own 24 chats (log 025) and 5 hard questions are kept word for word in a separate file and reported separately, because v0.1's answers to them were already known. The new questions were written after v0.1 had been tried, so they aim at weaknesses seen there.

**Checks before any model is asked.**
- 45 answers with a calculation, a date or a puzzle are computed again by the build program. **This found an error outside our own questions:** the author's house puzzle (Ali, Burak, Can) has two solutions, not one; both now count.
- Every automatic check is tested on a right and a wrong answer, and all 21 code and SQL questions on a right solution.
- Overlap with the 122,717 conversations of the v0.2 data: no whole question occurs; 41 of 4,829 runs of seven words do, mostly stock phrases and common code lines.

**Scoring.** 0, 1 or 2 points. The program measures what can be measured (sentence and word counts, JSON, forbidden words, code that has to pass tests); a broken rule allows 1 point at most. A judge reads all answers shuffled and without the model's name.

**Limits.** The assistant that helps with the project wrote the questions and will also judge, so the author scores a part too and the agreement is reported. Thirty questions per group show only large differences. Nobody outside the project has reviewed the questions. No model has been run on them yet.

**Next.** The author reviews the questions (`SORULAR.md`); then they are fixed by checksum and v0.1, the base model and Mert-Bilge answer them, v0.2 after its training.

## 031 · LoRA rank chosen: r=64 is better than r=16 at every point and costs almost nothing
**Date:** 2026-12-13 · **Stage:** Training

**Question.** v0.1 was trained with LoRA r=16. Does r=64 learn more from the same data, and what does it cost?

**Setting.** Colab, A100 with 40 GB, 4-bit base, batch 4 × 8, bf16, learning rate 2e-4, alpha = 2r. Both runs: the same 6,424 conversations in the same order, 200 steps, the same 400 validation conversations. The only intended difference is the rank.

| | r=16 | r=64 |
|---|---|---|
| Validation loss, step 100 | 1.474 | 1.458 |
| **Validation loss, step 200** | 1.4463 | **1.4211** |
| Speed (tokens/s, with evaluation) | 1,571 | 1,563 |
| Most GPU memory | 28.4 GB | 30.3 GB |

**Is it chance?** The training loss was compared at 40 points, on the same conversations each time, which neither run had seen before. r=64 is lower at all 40, by 0.029 on average. Each rank ran once, with one seed. With alpha = 2r a larger rank also takes larger effective steps, so part of the lead may be faster learning and may shrink in a long run.

**Decision.** r=64 for v0.2 (`scripts/make_colab_train.py`, default 64). The raw numbers are in `docs/runs/rank/summary.json`.

**The planned interruption.** r=64 was stopped at step 100 and continued from Drive: the first stop and resume with the real model on Colab. It worked, but the log said "0 optimizer state tensors copied back", where 216 were expected from log 022. A lost optimizer state would have harmed every resumed run, so this was checked with `scripts/check_resume.py --gpu`: a small model, the same optimizer, one GPU, stopped twice. The same "0" appears, and the final weights are identical to the uninterrupted run (difference 0.0); with the state deleted on purpose the difference is 0.73. The state is therefore restored completely; on one GPU it just needs no copying. The same holds for the optimizer of the main run (`adamw_torch_fused`). The message now says so.

**Limits.** A lower validation loss is not yet a better assistant: the few sample answers of both runs are equally good. The main run uses the unquantized base instead of 4-bit; its resume with the real model is covered only by the small-model check.

**Next.** The main run with r=64 on an A100 with 80 GB or a G4, after a separate approval. At the speed of log 028 about 8 to 9 hours with evaluation.

## 032 · Last check before the main run: the exact command killed and resumed, and three safeguards
**Date:** 2026-12-13 · **Stage:** Training

**Question.** The main run may not be repeatable: the compute units cover it once. Is everything in order, and what could still destroy it?

**Checks.**
- **Data.** All 121,600 training conversations passed through the real tokenizer: none empty, cut off, duplicated or without a trained part; 72,377,527 tokens, of which 41,256,266 are trained. The code in the notebook equals the repository, the data file equals the approved one.
- **Memory.** The largest batch of the chosen setting took 60 GB in the speed test with r=16. r=64 should add a few GB (an estimate); the card has 85.9 GB.
- **The exact command.** A small random model with the architecture and tokenizer of Bilge, on a local GPU, with the options the Colab job passes. With the whole data set it plans 3,800 steps. Two deviations, because the local card has 4 GB: texts cut at 256 tokens, and the first 22,000 conversations (611 steps) for the comparison. One run was killed after step 300, its local files deleted, and continued from the copy; the other ran through. Same examples at every step, none seen twice, and **final weights identical (difference 0.0)**.

**Found by reading the code as if it had to fail, and fixed.**
1. Only the newest two checkpoints stayed on Drive. A run going bad at night would have replaced every good one. Now each 600th step is kept for good.
2. A broken run went on, and the Trainer's log hides NaN losses. Training now stops with an error, before saving, if the loss or the gradient is not finite or the validation loss rises 0.1 above its best value.
3. One Drive error at the very end could have lost the result. The copy is now repeated for up to 20 minutes.

The notebook also gives back any GPU below 75 GB at once. This worked on Colab the same day with a T4.

**Limits.** The unquantized 9B model has been timed on the 80 GB card, but not trained there for longer. The first 25 minutes of the main run are therefore read before it is left alone. The speed and price of a G4 are not measured.

**Next.** The author approved the main run (r=64, A100 80 GB or G4) on 2026-12-13; it starts when Colab provides such a card.

## 033 · One training setting for 40 GB and larger cards, and a full report after the run
**Date:** 2026-12-13 · **Stage:** Training, evaluation

**Why.** Colab kept giving a 40 GB A100 or a T4, never the 80 GB card. The author asked to include the 40 GB card, in the way that is best for quality.

**Setting.** The base stays unquantized. The micro-batch goes from 4 to 2 and the accumulation from 8 to 16, so every update still uses 32 conversations. On the 80 GB card this is 2 % slower (2,603 against 2,653 tokens/s, log 028). All cards use the same setting, so a run started on one type can continue on another. Only the limit for gradient checkpointing is measured per card; it trades memory for time and leaves the gradients unchanged. If memory still runs out, the job lowers this limit and continues from the last checkpoint. The time budget goes from 11 to 20 hours.

**Check (T08).** The new command with the small model, first 9,000 conversations, texts cut at 256 tokens: killed after step 150 and resumed, against an uninterrupted run. 266 steps, 4,245 micro-batches all distinct, **final weights identical (difference 0.0)**.

**Report.** Until now a finished run left only a log. The training notebook now goes on, once the adapter is safe on Drive:
- `scripts/measure_val.py`: loss and next-token accuracy on all 1,117 validation rows, per data source, for the base model and for v0.2;
- `scripts/evaluate.py`: the same 4,964 benchmark items and 160 tool questions the three older models answered;
- `scripts/report_run.py`: learning curves, training health, data mix, test results with 95 % intervals and paired tests, confusion matrices of the multiple-choice tests and of the decision to call a tool, sample answers and errors. Every chart is saved as PNG and SVG, in Turkish and English; all numbers are in `rapor.json`.

The steps ran end to end from the files inside the notebook with the small model; the benchmark step was killed on purpose during GSM8K, and the report was still written. An error in these steps cannot touch the training result. A second notebook, `5_rapor.ipynb`, shows the same report at any time without a GPU, also during training.

**Skill test.** The author approved the 329 questions of log 030. They are locked by checksum in `scripts/run_sezgitest.py`, and the three older models are answering them on Kaggle.

**Limits.** Unquantized training has not run on a real 40 GB card yet. An estimated 32 GB should fit; about 10 to 11 hours is an estimate too. The older models ran on a T4 and v0.2 will run on the training card, with the same 4-bit setting; 16-bit arithmetic can differ slightly between cards, so a close result must be repeated on a T4 before it is published.

**Next.** The main run on an A100 (40 or 80 GB) or a G4. Its first 25 minutes are read before it is left alone.

## 034 · v0.2 is trained: tool calling much better, science slightly better, maths unchanged, and a bias towards option A
**Date:** 2026-12-14 · **Stage:** Training, evaluation

**Run (S02).** Colab A100 80 GB, unquantized base, LoRA r=64, 121,600 conversations, one epoch: 3,800 steps, 72,377,527 tokens, 8.57 hours, 2,346 tokens/s, at most 51.9 GB. No restart. The browser lost its connection once; the run did not notice.

**Learning.** Validation loss (400 rows) fell at every measurement from 1.364 (step 400) to 1.1925 (step 3,600) and ended at 1.1929. It was flat at the end, with no sign of overfitting. The gradient peaks about every 50 steps come from batches of very short conversations, which the length-grouped order puts together.

| All 1,117 validation rows | Base | v0.2 |
|---|---|---|
| Loss | 1.698 | 1.256 |
| Next token right | 60.3 % | 67.6 % |

**Tests.** Same items and 4-bit setting for every model. v0.2 ran on the A100, the others on a T4.

| Test | Items | Base | v0.1 | **v0.2** | Mert-Bilge | v0.2 against v0.1 |
|---|---|---|---|---|---|---|
| ARC | 1,172 | 52.4 % | 60.1 % | **63.1 %** | 59.9 % | +3.0, p = 0.014 |
| HellaSwag | 1,554 | 47.4 % | 60.5 % | 58.0 % | **68.7 %** | −2.4, p = 0.06 |
| PIQA | 1,838 | 62.2 % | 70.3 % | 69.6 % | 70.8 % | −0.7, p = 0.49 |
| GSM8K | 400 | 55.5 % | 65.0 % | 63.5 % | 66.0 % | −1.5, p = 0.63 |
| Own tool test | 160 | 36.9 % | 48.1 % | **69.4 %** | 41.9 % | +21.2, p < 0.001 |

Against Mert-Bilge, v0.2 is better on ARC (p = 0.03) and tools (p < 0.001), worse on HellaSwag (p < 0.001), and not distinguishable on PIQA and GSM8K. The p values are not corrected for the 15 comparisons; the two ARC results would not survive a correction.

**Findings.**
1. **Tool calling.** Complete requests 44 of 50 (v0.1: 43), two calls 13 of 15 (11), no tool needed 25 of 30 (11), after a result 14 of 15 (11). All six errors on complete requests are wrong dates.
2. **It still invents missing values.** It asks in 15 of 50 incomplete requests (v0.1: 1) and calls in 32, for example a transfer of 18,500 TL to the recipient "Kayıtlı Alıcı" (registered recipient). Pairs, the main metric: 15 of 50 (v0.1: 1, Mert-Bilge: 4). Calls must not be executed without confirmation.
3. **Maths did not improve,** although 6,803 translated GSM8K training problems and 4,133 other maths conversations were added. 13 of 400 answers repeat themselves until the limit, and all 13 are wrong.
4. **Bias towards option A.** v0.2 chooses A in 49 % of the HellaSwag items (right: 24 %) and in 65 % of the PIQA items (right: 50 %). The training data does not explain it: where the answer letter could be read, A is right in 533 of 2,662 cases. In HellaSwag a letter is its most likely first token in only 61 % of the items (v0.1: 92 %, Mert-Bilge: 100 %), so the test forces an answer form it does not want to give. How much of the HellaSwag result is this bias is not known.

**Skill test, first part (E05).** Base, v0.1 and Mert-Bilge answered the 329 questions of log 030 on Kaggle. Questions with automatic checks where all checks pass, of 159: base 54, v0.1 99, Mert-Bilge 112 (v0.1 against Mert-Bilge p = 0.04). v0.1 did not finish 7 answers. This is not the score; the judging without names is still to be done.

**Fixed.** The speed chart of the report was empty: it read a field that only the printed log contains, and the test used the same wrong name.

**Limits.** One run with one seed. v0.2 differs from v0.1 in data, data amount and rank, so no improvement can be credited to one of them. A T4 repeat is still due for close results.

**Next.** v0.2 answers the 329 questions on a T4. A separate check of the option bias: the same HellaSwag items with the options in rotated order, for all four models; the result above stays as the official one. Then the author decides about the release.

## 035 · Skill test, automatic part: v0.2 is level with v0.1 and behind Mert-Bilge; the A100 results hold on a T4
**Date:** 2026-12-14 · **Stage:** Evaluation

**Run (E06).** Kaggle, two T4s, the adapter of log 034 (checksum verified). One card: the 329 locked questions. The other: the benchmarks of log 034 again, because the older models had been measured on a T4.

**Same results on both cards.**

| Correct | Items | A100 | T4 | Items judged differently |
|---|---|---|---|---|
| ARC | 1,172 | 739 | 739 | 2 |
| HellaSwag | 1,554 | 902 | 902 | 2 |
| PIQA | 1,838 | 1,280 | 1,278 | 8 |
| GSM8K | 400 | 254 | 259 | 9 |
| Own tool test | 160 | 111 | 111 | 0 |

No conclusion of log 034 changes. The T4 numbers are the ones to publish, since all four models then ran on the same type of card (`docs/runs/v02_main/t4/`).

**Skill test.** Questions with automatic checks where all checks pass, of 159:

| Base | v0.1 | **v0.2** | Mert-Bilge |
|---|---|---|---|
| 54 | 99 | **98** | 112 |

- v0.2 against v0.1: 16 questions won, 17 lost, p = 1.0. **Six times the data and a larger rank gave no measurable gain in following rules, code and short reasoning.**
- v0.2 against Mert-Bilge: 9 won, 23 lost, p = 0.02.
- v0.2 does not finish 7 answers, like v0.1; Mert-Bilge finishes all.
- Examples of errors: it forgets the name given earlier in the conversation, uses a library that the question forbids, answers in English although Turkish was demanded, and takes 1/7 instead of 2/7 of the passengers.

**What this does not say.** The checks cover rules and short results, not how good, natural or true an open answer is. 170 questions have no automatic check at all. The judging decides.

**Judging.** `scripts/make_judging.py` builds an offline page for the author: 16 open questions from nine groups, the answers of v0.1, v0.2 and Mert-Bilge, 48 in shuffled order, without names. The key stays in a separate file.

**Limit.** The assistant that helps with the project has already seen some answers with the model names while checking the runs, so its own judging is not fully blind. This makes the author's part more important.

**Next.** The author scores the 48 answers. The option-order check of log 034. Then the decision about the release.

## 036 · The author's blind scores: no measurable difference between v0.1, v0.2 and Mert-Bilge on 16 open questions
**Date:** 2026-12-14 · **Stage:** Evaluation

**Judging (E07).** The author scored 48 answers (16 open questions, three models) with 0, 1 or 2 points, shuffled and without model names. The key was joined only afterwards. Scores: `docs/runs/sezgitest/puan_gelistirici.json`.

| | v0.1 | **v0.2** | Mert-Bilge |
|---|---|---|---|
| Points, of 32 | 21 | **19** | 23 |
| Full marks | 9 | 7 | 10 |
| Wrong | 4 | 4 | 3 |

v0.2 against v0.1: 2 questions better, 3 worse, 11 equal (exact sign-flip test, p = 0.75). Against Mert-Bilge: 1 better, 4 worse, 11 equal (p = 0.31).

**Reading.** Sixteen questions can only show very large differences; these are not. There is no sign that v0.2 writes better open answers than v0.1.

**What v0.2 lost points for.**
- Repetition: it finds that the records contain no refrigerator, then lists the same products without end.
- It answers "Who won the competition?" by repeating the question instead of asking which one.
- Logic: it concludes that some roses must wilt quickly. Mert-Bilge makes the same error.
- All three models fail on two questions: the hint of a guest who feels cold, and a natural English version of "Kolay gelsin".

**Conclusion over logs 034 to 036.** The proven gain of v0.2 is tool calling, with a small one in science questions. Chat, rule following and maths are at the level of v0.1. "The best Turkish Bilge in everything" would be a wrong claim.

**Limit.** One judge, one sample. The other answers have not been judged.

**Next.** The author decides: release v0.2 as it is, with these results, or first try one short corrective training against repetition and invented values.

## 037 · The new Mert-Bilge (Kıvılcım) is ahead of v0.2 on ARC and HellaSwag, v0.2 is ahead on tools; part of the gap is answer form
**Date:** 2026-12-14 · **Stage:** Evaluation, data inspection

**Why.** Mert-Bilge was renamed `merterbak/Kivilcim-Bilge-9B-Instruct-TR` and got new weights on 2026-12-13. Its model card describes 200,233 conversations, two epochs and a preference training (DPO) with 1,957 pairs. All "Mert-Bilge" results up to log 036 belong to the older version.

**Run (E08).** Kaggle, two T4s, revision `18219d3c`, its own chat template, the same items and 4-bit setting as v0.2. Comparison: `scripts/compare_rival.py`, `docs/runs/kivilcim/comparison.json`.

| Test | Items | **v0.2** | Mert-Bilge, old | Kıvılcım | Kıvılcım against v0.2 |
|---|---|---|---|---|---|
| ARC | 1,172 | 63.1 % | 59.9 % | **69.4 %** | +6.3, p < 0.001 |
| HellaSwag | 1,554 | 58.0 % | 68.7 % | **68.3 %** | +10.3, p < 0.001 |
| PIQA | 1,838 | 69.5 % | 70.8 % | 69.0 % | −0.5, p = 0.64 |
| GSM8K | 400 | 64.8 % | 66.0 % | 68.2 % | +3.5, p = 0.14 |
| Own tool test | 160 | **69.4 %** | 41.9 % | 43.8 % | −25.6, p < 0.001 |
| Skill test, automatic part | 159 | 98 | 112 | 103 | 23 won, 18 lost, p = 0.53 |

**Tools in detail** (v0.2 / Kıvılcım): complete requests 44 / 20 of 50, missing value 15 / 20 of 50, two calls 13 / 0 of 15, no tool needed 25 / 27 of 30, after a result 14 / 3 of 15, pairs 15 / 4 of 50.

**Where the ARC gap comes from.** The question ends with "write only the letter". In 413 of the 1,172 ARC items, v0.2's most likely first token is not a letter; Kıvılcım's always is.

| ARC items | Number | v0.2 | Kıvılcım |
|---|---|---|---|
| v0.2 wants to start with a letter | 759 | 70.4 % | 72.1 % |
| v0.2 wants to start with something else | 413 | 49.6 % | 64.4 % |

About 61 of the 74 items between the two models lie in the second group. In HellaSwag it is about 87 of 160. So v0.2 often does not follow the instruction about the answer form, and the test then forces a letter. This is a hypothesis, not a proof: these items are also harder for Kıvılcım, and nobody has read what v0.2 would write instead.

**Inspection of the v0.2 training data.**
- *Repetition.* 354 of about 303,000 answers were flagged. The sampled ones were mostly legitimate (songs, tables, code), and sampled answers without final punctuation were complete. The data does not explain the loops.
- *Missing values.* About 11,200 tool conversations call at once; about 1,103 ask for a value first. The asking examples exist, but they are one in eleven. An earlier statement in this project that there were none was wrong: it had looked at one source only.

**Conclusion.** Removing rows or adding more of the same kind is unlikely to help. The next attempt is a preference training on v0.2's own answers: several answers to one prompt, right and wrong separated by automatic checks.

**Consequence for honesty.** The plan now reacts to errors seen in ARC, HellaSwag, the tool test and the skill test. Their questions stay out of training, but they are no longer untouched tests for the next version. This will be stated with its results, and a benchmark not used so far will be added.

**Limits.** The p values are not corrected for the number of comparisons. The open answers of Kıvılcım have not been judged.

**Next.** A prompt pool for the preference data, with counts and examples for the author's approval before any training.

## 038 · Prompt pool for the preference training: 5,000 prompts whose answers a program can check
**Date:** 2026-12-14 · **Stage:** Data

**Aim.** v0.2 will write several answers to each prompt, and automatic checks will separate right from wrong ones. This step (D14) collects the prompts only. No answer has been generated and nothing has been trained.

| Group | Prompts | Right means |
|---|---|---|
| Maths (translated GSM8K training problems) | 900 | the known final number |
| Rules about the form of the answer | 1,200 | the rule is kept (13 kinds, code of the skill test) |
| Rule given in the first turn, question later | 250 | the same |
| Detail of the first turn asked for later | 150 | the detail is in the answer |
| Multiple choice, only the letter wanted | 600 | exactly one letter, the right one |
| Tool call with all values present | 500 | the right tool with the values of the request |
| Tool call with a missing value | 600 | asks, does not call |
| Tools offered, none needed | 300 | does not call |
| Ordinary questions | 500 | finishes without endless repetition |

**Sources.** The v0.2 training pool, and EuroMultiSynth questions not used so far. Validation rows were not used. Prompts that share long word sequences with a benchmark, or seven words in a row with the tool test or the skill test, are dropped (2 cases). Counts: `docs/data_pref_prompts.json`, script: `scripts/build_pref_prompts.py`.

**Corrected after reading the first draft.**
- Requests that only needed a confirmation had been counted as "missing value". Now the later call must use a required value that appears only in the second message: 783 candidates instead of 1,402.
- About 70 % of the unused EuroMultiSynth questions mention Istanbul. They now get at most one place in eight.
- Some prompts named two home cities. They are removed.

**Limits.**
- The rule kinds resemble those of the skill test and use the same checking code. The questions differ, but a gain there will partly be practice in the same kind of task.
- The right letters and the reference answers come from the training data; a few may be wrong.
- The checks say nothing about style or truth of open answers.
- Code is missing: there are no Turkish programming questions with tests in the pool yet.

**Next.** The author looks at the examples. After approval v0.2 writes the answers on Kaggle; the pairs are shown again before training.

## 039 · v0.3, preference training on its own answers: two rounds broke tool calling, a balanced third round passes the release criteria
**Date:** 2026-12-15 · **Stage:** Data, training, evaluation

**Aim.** Correct v0.2 through preference training (DPO) on its own answers to the prompts of log 038. The target was to pass Kıvılcım without losing v0.2's lead in tool calling.

**Answers (Kaggle, two T4s, nf4).** v0.2 wrote one greedy answer and several sampled answers to each prompt. For prompts with no right answer it then got a second round with help: the rule repeated or made explicit, 10,632 answers, 1,385,605 tokens, 0 errors, 133 minutes. A helped answer may only be the chosen side, and it is judged against the original prompt (context distillation).

**Scorer errors found by reading samples.** Each one was fixed in `scripts/score_pref.py` and covered by a test.
- 81 helped answers still talked about the request ("Yeni cevap:", "isteğiniz doğrultusunda düzenledim"). 127 were nothing but the phrase the rule asked for. Both now count as unsure. Pairs: 3,047 → 2,986.
- 151 of 161 chosen answers to "answer in JSON" put the JSON in a code fence. The fence is removed only when the inside parses (85 answers). A first version broke 4 answers that held more than one JSON value; it was corrected before training.
- Tool answers without a call that claim an action ("kaydettim") or leave a placeholder ("[belirtilmedi]") are unsure. One chosen "no tool needed" answer was wrong, because a fitting tool did exist.
- One rule prompt gives at most one pair.

**An outside report, read with the author.** Accepted: the fences, the contradictory tool answer, the placeholders and false claims, and watching answer length. Rejected: oversampling the small groups three to five times (a risk of overfitting), and a learning rate of 5e-7 (advice for full fine-tuning; this is LoRA).

**First training (run v03, Colab A100 80 GB).** DPO with v0.2 as reference, beta 0.1, lr 1e-5, one epoch, SFT weight 0.1, 2,356 pairs, 232 held-out pairs, 148 steps, 0.33 h. On the held-out pairs the policy improved over the reference in 85–91 % of the pairs.

**Choosing a save on 491 held-out prompts (Kaggle T4, nf4, greedy).**

| Group | v0.2 | step 74 | step 111 | step 148 |
|---|---|---|---|---|
| Rules | 5 | 78 | 78 | 76 |
| Letter only | 17 | 57 | 58 | 57 |
| Keep a rule | 8 | 14 | 15 | 15 |
| Recall | 5 | 10 | 10 | 10 |
| Ask for a missing value | 19 | 47 | 48 | 48 |
| No tool needed | 32 | 35 | 35 | 35 |
| Open | 45 | 46 | 46 | 46 |
| Maths | 68 | 64 | 62 | 63 |
| **Tool call, complete request** | **42** | **10** | **12** | **12** |
| Total of 491 | 241 | 361 | 364 | 362 |

**Why the tool calls collapsed.** 178 pairs taught "ask, do not call" (missing value, no tool needed), and only 41 taught "call when the request is complete". In 30 of step 111's 37 failures it asked although everything was given. The pairs were unbalanced, and nothing in the held-out loss showed it: the loss measures the pairs, not the behaviour that the pairs leave out. This run is not released.

**Second round on its own mistakes (iterative DPO).** Step 111 answered the 1,264 training prompts of tool calls and maths (none held out):

| | Right | Wrong | Unsure | v0.2 had no right answer |
|---|---|---|---|---|
| Tool call (451) | 83 | 312 | 56 | 19 |
| Maths (813) | 553 | 228 | 32 | 70 |

Each wrong answer is the rejected side; v0.2's own right answer to the same prompt (closest in length) is the chosen side. That gives 293 new tool pairs and 158 new maths pairs, so 2,807 pairs in all, while the 232 held-out pairs are unchanged. "Call" pairs now number 334 against 178 "ask" pairs. The lengths are balanced (median 246 against 245 characters in maths). Script: `scripts/fix_pairs.py`, report: `docs/data_pref_fix_pairs.json`. The pairs were shown to the author and approved.

**Rule fixed before the second training.** All four saves answer the 491 held-out prompts. A save qualifies only if no group falls more than two right answers below v0.2; among those, the most right answers win. If none qualifies, nothing is released. On the first run's results the rule rejects all three saves and accepts v0.2.

**Before the second training the rule was made stricter.** At first only tool calls (40 of 49) and maths (66 of 87) were checked. The author asked that fixing one thing must never break another, so the rule became: no group may fall more than two right answers below v0.2, and all saves are compared. This was decided before the run.

**Second training (run v03b, Colab A100), same settings.** 2,807 pairs, 176 steps, 0.39 h. Selection on the same 491 prompts (A100, nf4, greedy):

| Group | v0.2 | step 44 | step 88 | step 132 | step 176 |
|---|---|---|---|---|---|
| Rules | 5 | 79 | 76 | 76 | 76 |
| Letter only | 17 | 56 | 56 | 58 | 58 |
| Keep a rule | 8 | 10 | 13 | 14 | 13 |
| Recall | 5 | 10 | 10 | 11 | 10 |
| Maths | 68 | 64 | 66 | 68 | 69 |
| Tool call, complete request | 42 | 42 | 43 | 44 | 44 |
| Open | 45 | 46 | 45 | 46 | 46 |
| No tool needed | 32 | 28 | 22 | 29 | 29 |
| **Ask for a missing value** | **19** | **3** | **2** | **12** | **12** |
| Total of 491 | 241 | 338 | 333 | 358 | 357 |

Tool calls and maths came back, and the gains of the first run stayed. But the pendulum swung the other way. With a value missing, step 176 now invents it in 14 of 51 prompts (v0.2: 10) and asks in 12 (v0.2: 19). No save met the rule, so no test ran and nothing was released.

**What went wrong a second time.** The 293 new pairs all pushed towards calling, and none pushed back. Their prompts were "complete" only by the required fields of the tool. A few were not truly complete ("civarda pizzacı" has no place), so asking was sometimes the better answer there. The weakness had been noticed and judged small. That was a mistake: a round that corrects one direction needs pairs for the opposite direction too.

**Third round (run v03c): balanced tool pairs only.** Step 176 answered the 1,265 training prompts of the three tool groups (Kaggle, two T4s):

| | Right | Wrong | Unsure |
|---|---|---|---|
| Complete request (451) | 414 | 7 | 30 |
| Missing value (549) | 160 | 106 (103 invent a value) | 283 |
| No tool needed (265) | 214 | 44 | 7 |

- Pairs away from calling: 197. These are 128 missing-value errors and 35 needless calls of step 176, each against a right answer of v0.2, plus 34 first-round pairs of the same kind. For 36 missing-value prompts v0.2 had no unhelped right answer, so a helped one was chosen, as in the first round.
- Pairs towards calling: 197. These are 3 errors of step 176, plus 194 call pairs of the second round.
- No pairs of other groups. The run continues step 176, and step 176 is also the reference, so groups that no pair touches have no reason to move.
- 394 pairs, 25 steps, 0.08 h, about one compute unit. Script: `scripts/tool_pairs.py`, report: `docs/data_pref_tool_pairs.json`.
- On the 16 held-out tool pairs, the share where the policy beats the reference went from 31 % (step 6) to 75 % (step 19) and 62 % (step 25).

**Selection and tests move to Kaggle (T4).** Compute units were short, and v0.2 and Kıvılcım were measured on a T4 too. All four saves and step 176 answer the 491 held-out prompts. The rule is unchanged.

**Release criteria, written before the tests.** The chosen save is released only if:
- the tool test is not significantly below v0.2 (69.4);
- ARC, HellaSwag, PIQA and GSM8K are not significantly below v0.2;
- the skill test is at least v0.2's 98 of 159.

Passing Kıvılcım is not a condition, and the card states what was measured, including where Kıvılcım is ahead.

**Selection (Kaggle, two T4s, 2.0 h).** Right answers on the 491 held-out prompts:

| Group | v0.2 | v03b step 176 | step 6 | step 12 | step 19 | step 25 |
|---|---|---|---|---|---|---|
| Rules | 5 | 75 | 76 | 78 | 80 | 80 |
| Letter only | 17 | 58 | 58 | 58 | 58 | 58 |
| Keep a rule | 8 | 13 | 14 | 13 | 14 | 13 |
| Recall | 5 | 10 | 10 | 10 | 10 | 10 |
| Maths | 68 | 71 | 68 | 69 | 70 | 70 |
| Tool call, complete request | 42 | 44 | 42 | 43 | 42 | 41 |
| Open | 45 | 46 | 46 | 46 | 46 | 46 |
| No tool needed | 32 | 29 | 32 | 32 | 32 | 32 |
| **Ask for a missing value** | **19** | **12** | **10** | **12** | **22** | **24** |
| Total of 491 | 241 | 358 | 356 | 361 | 374 | 374 |

The balanced round fixed what the second round broke without undoing the first. Asking for a missing value went from 12 to 24, above v0.2's 19; answers scored wrong there fell from 15 to 4. The first run had reached 48 here, but only by no longer calling; this round gets half of that while still calling. Needless calls are back to v0.2's level, and calls with complete requests lost three (44 to 41, within the margin). Steps 19 and 25 meet the rule and tie at 374. The rule gives a tie to the later step, so **step 25** was chosen (sha256 a3be1597ee9b3984…). Step 176 scored 358 on the T4 and 357 on the A100: the two GPUs differ by a few answers, so every model compared below is measured on a T4. The chosen save goes through every test on a T4 and is converted to GGUF.

**Tests of step 25 (E09, Kaggle, two T4s, 1.0 h).** Same items, settings and library versions as v0.2 and Kıvılcım. Script: `scripts/compare_v03.py`, results: `docs/runs/v03_main/`.

| Test | Items | v0.2 | **v0.3** | Kıvılcım | v0.3 against v0.2 | v0.3 against Kıvılcım |
|---|---|---|---|---|---|---|
| ARC | 1,172 | 63.1 % | **69.3 %** | 69.4 % | +6.2, p < 0.001 | −0.1, p = 1.0 |
| HellaSwag | 1,554 | 58.0 % | 60.5 % | **68.3 %** | +2.4, p = 0.005 | −7.9, p < 0.001 |
| PIQA | 1,838 | 69.5 % | **73.2 %** | 69.0 % | +3.7, p < 0.001 | +4.2, p < 0.001 |
| GSM8K | 400 | 64.8 % | 61.5 % | **68.2 %** | −3.2, p = 0.09 | −6.8, p = 0.004 |
| Own tool test | 160 | **69.4 %** | 67.5 % | 43.8 % | −1.9, p = 0.61 | +23.8, p < 0.001 |
| Skill test, automatic part | 159 | 98 | 99 | **103** | 10 won, 9 lost, p = 1.0 | 18 won, 22 lost, p = 0.64 |

**All release criteria are met.** No test is significantly below v0.2, and the skill test reaches 99 of 159. The author decides about the release.

**Findings.**
1. **The main gain is the answer form.** v0.3 starts every ARC and HellaSwag answer with a letter (v0.2: 65 % and 60 % of the items). This supports the hypothesis of log 037. The ARC gap to Kıvılcım is gone, and on PIQA v0.3 is ahead of both.
2. **HellaSwag stays clearly behind Kıvılcım.** The bias towards option A remains: v0.3 chooses A in 51 % of the items (v0.2: 49 %, Kıvılcım: 40 %).
3. **Maths fell slightly.** GSM8K 246 of 400 against 259: 31 problems lost, 18 won, not significant. Answers that run to the length limit rose from 13 to 20. On the held-out maths prompts of the selection, maths had held (68 to 70), so the selection did not see this.
4. **The tool gains did not carry over to the independent tool test.** On the held-out preference prompts, asking for a missing value rose from 19 to 24. On the tool test, which was written separately with other tools and wording, it is 14 of 50 (v0.2: 15), no tool needed 23 of 30 (v0.2: 25), and pairs 13 of 50 (v0.2: 15). The round taught the behaviour of its own prompt pool more than a general one. Inventing missing values remains the main weakness.
5. **Skill test level.** 99 against 98; 9 answers not finished (v0.2: 7, Kıvılcım: 3).

**Limits.**
- The recall prompts come from two templates only.
- The scorer checks only the required values of a call. Some chosen tool answers call although a detail such as the place is missing ("civarda pizzacı").
- The held-out prompts come from the same pool as the training prompts, so they measure the trained behaviour, not transfer. Finding 4 shows the difference.
- The open answers of v0.3 have not been judged.
- The benchmark not used so far, promised in log 037, has not been added yet.
- One run per round, one seed.

**GGUF (Kaggle CPU, same llama.cpp commit as v0.2).** The merge equals base + adapter up to rounding in all 252 layers (same top token at 473 of 473 positions in f16). The tokenizer of both files matches the original on 4 of 4 texts. The Q4_K_M file answers "Sen kimsin?" with "Ben Sezgi … Abdullah Doğan tarafından eğitilmiş bir yapay zeka asistanıyım".

| File | Size | sha256 |
|---|---|---|
| Sezgi-Bilge-9B-v0.3-Q8_0.gguf | 9.6 GB | `735402b077901637…` |
| Sezgi-Bilge-9B-v0.3-Q4_K_M.gguf | 5.5 GB | `c9a67a0af3cb9063…` |

The GGUF files were not run through the tests; the tests above used the adapter in 4-bit NF4.

**Merged bf16 weights (Kaggle CPU, job `sezgi-v03-birlesik`).** The same merge check passes; rounding to bf16 changes the top token at 3 of 473 positions (mean KL 0.00004). 17 GB in four files, with the chat template and repetition penalty 1.0. They stay a private Kaggle output until the release.

**Hugging Face upload (2026-12-16, job `sezgi-v03-yukleme`).** With the author's approval, two private repositories were created and filled in one commit each: the merged bf16 weights with the LoRA adapter under `lora/` and the model cards, and the two GGUF files with their card. Every large file was checked against the hashes above before the upload, and the hashes Hugging Face stores were compared again afterwards: 6 of 6 and 2 of 2 match. The token came from a Kaggle secret and does not appear in the log. Afterwards the author renamed the Hugging Face account from `AbdullahProgrammerX` to `abdullahdogan`. The repositories moved with it, now `abdullahdogan/Sezgi-Bilge-9B-Instruct-TR` and `abdullahdogan/Sezgi-Bilge-9B-Instruct-TR-GGUF`. The cards were updated to the new links (job `sezgi-v03-kartlar`, cards only). Both repositories stay private until the release.

**Next.** The author decides about the release day; GitHub and Hugging Face are made public together.

---

## 040 · The Turkish tool test prepared for publication: a stand-alone scorer that agrees on 640 of 640 decisions
**Date:** 2026-12-16 · **Stage:** Evaluation

**Question.** Can the Turkish tool test of log 019 be published so that others can run it with their own models and get the same numbers as ours for the same answers?

**Package** (`scripts/build_tooltr_release.py`, card `docs/TOOLTR_CARD.md`, scorer `eval/tooltr/score.py`). Name `turkish-tool-calling-test`, licence CC BY 4.0, both chosen by the author.
- Every row has the conversation in the standard chat form (`messages`, `tools`) for a model's own chat template, and the exact messages of our runs (`prompt`).
- `expected` says whether the right action is a call, a question or an answer, with the calls or the key words.
- Nested fields are JSON strings, because their value types differ between rows and the dataset viewer needs one type per column.
- The scorer uses only the Python standard library.

**Checks.**
| Check | Result |
|---|---|
| Automatic check of the items: offered tool, required and extra arguments, dates against the stated day (14 Oct 2026 is a Wednesday), same tools in each pair | 0 problems in 160 items |
| Public scorer against `bilgetr/tooltr.py` on the stored answers of the base model, v0.2, v0.3 and Kıvılcım | 640 of 640 decisions equal; 36.9 / 69.4 / 67.5 / 43.8 % as published |
| Standard form rendered with Sezgi's chat template against the `prompt` field | 160 of 160 identical |

A first draft of the card said that even the best model asks in fewer than a third of the incomplete requests. That was wrong: the base model asks in 30 of 50, because it rarely calls at all. The card now separates the two behaviours.

**Reading of the items.** The `missing`, `none` and `followup` items were read once more. One wording is stiff (p08-missing). No item was changed.

**Limits.** The items were drafted with an AI assistant (log 019). The card states this, and the build refuses to make the public files until the author's review statement replaces a placeholder in the card.

**Review by the author (2026-12-16).** The author read all 160 items, with a second AI tool's report as a checklist. That report's points on the scorer were already covered: diacritics and case are folded ("doğalgaz" = "dogalgaz"), and the schema says the interest is a percentage. A suggestion to write "ask if missing" into a tool description was rejected, because it would give the answer away. Five requests read stiffly (p08, p10, p40, p44, n08); the author decided to keep every item unchanged, so that the published numbers belong to exactly these items (version 1.0).

**Published** on 2026-12-16 as [abdullahdogan/turkish-tool-calling-test](https://huggingface.co/datasets/abdullahdogan/turkish-tool-calling-test) (job `sezgi-arac-testi-yukleme`): created private, the three files read back byte for byte, then made public by the author; the dataset viewer reads all 160 rows. The model cards link to it.
